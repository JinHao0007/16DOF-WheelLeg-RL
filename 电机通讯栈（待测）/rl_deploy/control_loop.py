"""控制主循环：50 Hz，读状态 → 拼观测 → 推理 → 缩放 → 下发。

三个阶段（对应老狗 hardware_bridge 的启动状态机）：

    BOOT  保持默认姿态，kp=0、只留阻尼          —— 上电先"扶住"，防止抽搐
    RAMP  kp 从 kp_scale_start 线性升到 100%    —— 1.5 s 内慢慢变硬
    RUN   接策略

这一层不含任何与硬件型号相关的常量：频率、维度、缩放、默认姿态、kp/kd 全部来自
contract；状态从 MotorBus + ImuSource 来；动作从 Policy 来。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional

from contract import Contract
from hardware import ImuSource, MotorBus, MotorReading
from obs_builder import ObsBuilder, RobotState
from policy import Policy, PolicyError
from safety import SafetyMonitor, damping_targets

PHASE_BOOT = "boot"
PHASE_RAMP = "ramp"
PHASE_RUN = "run"
PHASE_HOLD = "hold"   # 第 8 轮 P0：wrapper 兜底返回的相位（原来未定义→NameError）


@dataclass
class StepResult:
    index: int
    phase: str
    obs_dim: int
    action: List[float]
    target_pos: List[float]
    target_vel: List[float]
    obs_max: float
    obs_mean: float = 0.0
    kp_leg: float = 0.0
    safety: str = ""


class ControlLoop:
    def __init__(
        self,
        contract: Contract,
        policy: Policy,
        bus: MotorBus,
        imu: ImuSource,
        safety: Optional[SafetyMonitor] = None,
        soft_start: bool = True,
        kp_cap: Optional[float] = None,
    ) -> None:
        self.contract = contract
        self.policy = policy
        self.bus = bus
        self.imu = imu
        self.obs_builder = ObsBuilder(contract)
        self.safety = safety or SafetyMonitor(contract)

        startup = contract.startup
        self.hold_s = float(startup.get("hold_s", 0.4)) if soft_start else 0.0
        self.ramp_s = float(startup.get("ramp_s", 1.5)) if soft_start else 0.0
        self.kp_scale_start = float(startup.get("kp_scale_start", 0.125))
        self.hold_kd = float(startup.get("hold_kd", 2.0))
        # 强制使能（--force-unverified）时的降刚度上限；0 = 不限
        self.kp_cap = float(kp_cap or 0.0)

        n = contract.action_dim
        self.command: List[float] = [0.0, 0.0, 0.0]
        self.last_action: List[float] = [0.0] * n
        self.step_index = 0
        self.holding = False
        self._latch = ""
        self._ok_streak = 0
        self.last_reading: Optional[MotorReading] = None
        self.last_state: Optional[RobotState] = None
        self._dt = 1.0 / contract.policy_hz
        # 阶段状态机 + 时间基准：帧计数不能当墙钟，恢复必须重新爬坡
        self._phase = PHASE_BOOT
        self._phase_t = 0.0
        self._t = 0.0
        self._t0 = None
        self._wall = False
        self._max_offset = float(contract.safety.get("max_target_offset", 2.4))
        self._max_wheel_vel = float(contract.safety.get("max_wheel_vel", 30.0))
        # U-346-Load-v3：上一拍实际下发的轮速目标（限幅后），下一帧填进观测 [342,346)
        self._last_wheel_target: List[float] = [0.0, 0.0, 0.0, 0.0]

    # ------------------------------------------------------------------ 命令
    def set_command(self, vx: float, vy: float, yaw: float) -> None:
        lim = self.contract.command_limit
        out = []
        for v, l in zip((vx, vy, yaw), lim):
            # B2-06：NaN 不能用 min/max 夹（CPython 会把 NaN 变成上限），必须先判非法→0
            if not math.isfinite(v):
                v = 0.0
            out.append(max(-l, min(l, v)))
        self.command = out

    def _recoverable(self, reason: str) -> bool:
        """只有这几种故障可以"连续 10 帧正常后自动恢复"，其余必须人工 reset()。"""
        return ("反馈超时" in reason) or ("观测构建失败" in reason)

    def reset(self) -> None:
        """人工复位：清锁存、回到 BOOT（kp 从 0 重新爬）。"""
        self.holding = False
        self._latch = ""
        self._ok_streak = 0
        self._phase, self._phase_t = PHASE_BOOT, self._t
        self._last_wheel_target = [0.0, 0.0, 0.0, 0.0]

    # ------------------------------------------------------------------ 阶段
    def phase_at(self, t: float) -> str:
        if t < self.hold_s:
            return PHASE_BOOT
        if t < self.hold_s + self.ramp_s:
            return PHASE_RAMP
        return PHASE_RUN

    def _leg_kp(self, kp: float) -> float:
        """腿关节 kp 的最终值（受强制使能的降刚度上限约束）。"""
        return min(kp, self.kp_cap) if self.kp_cap > 0 else kp

    def kp_alpha(self, t: float) -> float:
        """纯函数版（按 t 推算阶段）；运行时阶段请看 self._phase / self.alpha()。"""
        phase = self.phase_at(t)
        if phase == PHASE_BOOT:
            return 0.0
        if phase == PHASE_RUN:
            return 1.0
        progress = (t - self.hold_s) / max(self.ramp_s, 1e-9)
        return self.kp_scale_start + (1.0 - self.kp_scale_start) * min(1.0, progress)

    def alpha(self) -> float:
        """运行时 kp 系数：由状态机 + 当前阶段起点时间决定。"""
        if self._phase == PHASE_BOOT:
            return 0.0
        if self._phase == PHASE_RUN:
            return 1.0
        progress = (self._t - self._phase_t) / max(self.ramp_s, 1e-9)
        return self.kp_scale_start + (1.0 - self.kp_scale_start) * min(1.0, progress)

    def _advance(self) -> None:
        if self._phase == PHASE_BOOT and self._t - self._phase_t >= self.hold_s:
            self._phase, self._phase_t = PHASE_RAMP, self._t
        if self._phase == PHASE_RAMP and self._t - self._phase_t >= self.ramp_s:
            self._phase = PHASE_RUN

    # ------------------------------------------------------------------ 单步
    def step(self) -> StepResult:
        """外层兜底：任何未预料的异常都不许直接冒泡（否则 finally 只失能、满 kp 摔）。"""
        try:
            return self._step()
        except Exception as exc:  # noqa: BLE001
            reason = "内部异常：%s: %s" % (type(exc).__name__, exc)
            self.safety.last_warning = reason
            if not self._latch or self._recoverable(self._latch):
                self._latch = reason
            self.holding = True
            self._ok_streak = 0
            self.command = [0.0, 0.0, 0.0]
            self.step_index += 1
            pos = list(self.last_reading.pos) if self.last_reading is not None \
                else list(self.contract.default_dof_pos)
            try:
                n = len(pos)
                self.bus.write(pos, [0.0] * n, [0.0] * n, [self.safety.damp_kd] * n)
            except Exception:  # noqa: BLE001
                pass
            self._last_wheel_target = [0.0, 0.0, 0.0, 0.0]
            # 第 8 轮 P1：target 必须与关节数一致（logger.make_row 会按下标取）
            return StepResult(self.step_index, PHASE_HOLD, 0,
                              [0.0] * self.contract.action_dim, pos, [0.0] * len(pos),
                              0.0, 0.0, 0.0, reason)

    def _step(self) -> StepResult:
        reading = self.bus.read()
        gyro, gravity = self.imu.read()
        state = RobotState(
            gyro=list(gyro),
            projected_gravity=list(gravity),
            command=list(self.command),
            joint_pos=list(reading.pos),
            joint_vel=list(reading.vel),
            motor_torque=list(reading.torque),
            wheel_speed_target=list(self._last_wheel_target),
            stamp=time.monotonic(),
        )
        self.last_reading = reading
        self.last_state = state
        self.step_index += 1

        # realtime 下 t 取 max(帧计数×dt, 墙钟)：排队久了不会提前进下一阶段
        if self._t0 is None:
            self._t0 = time.monotonic()
        self._t += self._dt
        if self._wall:
            self._t = max(self._t, time.monotonic() - self._t0)
        # HOLD 期间冻结阶段：否则 BOOT/RAMP 会在"锁死"期间悄悄走完
        if not self.holding:
            self._advance()
        c = self.contract

        # 1) 安全门（必须先于观测：观测层遇 NaN 抛异常，安全层遇 NaN 应 HOLD）
        verdict = self.safety.check(state, reading)
        if not verdict.ok:
            self._ok_streak = 0   # P1（第 3 轮）：抖动下一次正常不能保留旧计数
            # 第 10 轮 P1：已有"不可恢复"锁存时，绝不能被后来的"反馈超时"
            # 覆盖——_recoverable() 是子串匹配，"反馈超时"会命中并把倾角/过温/欠压
            # 放行成 10 帧后自动恢复。只有空锁存或可恢复锁存才允许替换。
            if (not self.holding
                    or (self._recoverable(self._latch) and self._latch != verdict.reason)):
                # B2-05：新故障锁存原因，并清零外部命令与"上一帧动作"，
                # 否则扶正/扰动消失的第一帧就会按跳闸前的 vx 续跑。
                self._latch = verdict.reason
                self.command = [0.0, 0.0, 0.0]
            elif self._latch != verdict.reason:
                # 不可恢复锁存期间的新故障只记告警，不改锁存
                self.safety.last_warning = verdict.reason
            self.holding = True
        elif self.holding:
            self._ok_streak += 1
            # 只有"可恢复"故障才自动恢复；倾角/过温/欠压/发送失败必须人工 reset()
            if self._ok_streak >= 10 and self._recoverable(self._latch):
                self.holding = False
                self._latch = ""
                self._phase, self._phase_t = PHASE_RAMP, self._t

        # 2) 观测：只在可以走策略时拼；坏帧不拼，避免把 NaN 送进策略/日志
        obs = []
        if verdict.ok:
            try:
                obs = self.obs_builder.build(state, self.last_action)
            except ValueError as exc:
                # P1（第 3 轮）：观测坏了必须锁存；第 4 轮：不能把"过热/姿态/欠压"这类
                # 不可恢复锁存降级成可自动恢复的"观测构建失败"
                self.safety.last_warning = "观测构建失败：%s" % exc
                self.holding = True
                if not self._latch or self._recoverable(self._latch):
                    self._latch = "观测构建失败"
                self._ok_streak = 0
                self.command = [0.0, 0.0, 0.0]
                self._phase, self._phase_t = PHASE_RAMP, self._t

        # 阶段必须在恢复/hold 之后重新读，不能用 step 开头的快照（否则恢复第一帧会走 RUN 分支）
        phase = PHASE_RAMP if self.holding else self._phase
        alpha = self.alpha()

        # 3) BOOT/RAMP/HOLD：保持默认姿态，kp 按 alpha 放大
        if phase != PHASE_RUN or self.holding:
            pos = list(c.default_dof_pos)
            vel = [0.0] * c.action_dim
            kp = [0.0] * c.action_dim
            kd = [0.0] * c.action_dim
            kp_leg = self._leg_kp(c.leg_kp * alpha) if not self.holding else 0.0
            for i in range(c.action_dim):
                if i < 12:
                    kp[i] = kp_leg
                    kd[i] = self.hold_kd if (phase == PHASE_BOOT or self.holding) else c.leg_kd
                else:
                    kp[i] = 0.0
                    kd[i] = c.wheel_kd if not self.holding else self.safety.damp_kd
            if self.holding:
                pos, vel, kp, kd = damping_targets(reading, self.safety.damp_kd)
            sent = self.bus.write(pos, vel, kp, kd)
            self._last_wheel_target = [0.0, 0.0, 0.0, 0.0]   # 保持/爬坡阶段轮目标为 0
            if sent != c.action_dim:
                # B2-02：一帧 16 条发不全 = 电机在按旧目标跑，立即锁存停机
                self.holding = True
                self._latch = "发送失败 %d/%d 帧" % (sent, c.action_dim)
                self.command = [0.0, 0.0, 0.0]
                kp = [0.0] * c.action_dim
                kd = [self.safety.damp_kd] * c.action_dim
                pos, vel = list(reading.pos), [0.0] * c.action_dim
                self.bus.write(pos, vel, kp, kd)
                kp_leg = 0.0   # 第 10 轮 P2：这一行实物收到的是 kp=0，日志不能写旧值
            # 不清零 last_action：恢复后策略应按"上一帧真实动作"续上，而不是看到全 0
            return StepResult(
                self.step_index, phase if not self.holding else "hold", len(obs),
                list(self.last_action), pos, vel,
                max(abs(v) for v in obs) if obs else 0.0,
                sum(obs) / len(obs) if obs else 0.0,
                kp_leg, self.safety.last_reason,
            )

        # 4) RUN：推理 → 动作 → 目标
        # B6-P1：策略抛异常时如果直接冒泡，finally 只发 stop_all（kp=0、无阻尼），
        # 满 kp 的腿会自由摔倒。这里捕获 → 锁存 + 阻尼保持。
        try:
            action = self.policy.act(obs)
        except PolicyError as exc:
            self.holding = True
            self._latch = "策略推理失败：%s" % exc
            self.safety.last_warning = self._latch
            pos, vel = list(reading.pos), [0.0] * c.action_dim
            kp = [0.0] * c.action_dim
            kd = [self.safety.damp_kd] * c.action_dim
            self.bus.write(pos, vel, kp, kd)
            self._last_wheel_target = [0.0, 0.0, 0.0, 0.0]
            return StepResult(
                self.step_index, "hold", len(obs), list(self.last_action),
                pos, vel, 0.0, 0.0, 0.0, self._latch,
            )
        target_pos = [0.0] * c.action_dim
        target_vel = [0.0] * c.action_dim
        kp = [0.0] * c.action_dim
        kd = [0.0] * c.action_dim
        # 缩放放在图里还是部署端，只能有一个（象限 III-2）。两边都乘 = 目标翻 16 倍。
        inside = bool(c.action_scale_inside_graph)
        # NaN/Inf 不能用 min/max 过滤：Python 的 min/max 会把 NaN 静默变成边界值，
        # 等于"策略崩了却下发一个满幅指令"。这里先整帧判别，坏帧按 0 动作处理。
        if not all(math.isfinite(a) for a in action):
            self.safety.last_warning = "策略输出含 NaN/Inf，本帧动作按 0 处理"
            action = [0.0 if not math.isfinite(a) else a for a in action]
        pairs = c.joint_pairs()
        for i in range(c.action_dim):
            offset = action[i] if inside else c.action_scale[i] * action[i]
            if i < 12:
                # 限幅 1：单关节相对默认姿态的最大偏离（契约 max_target_offset）
                offset = max(-self._max_offset, min(self._max_offset, offset))
                target = c.default_dof_pos[i] + offset
                # 限幅 2：机械行程（04 robot.joint_limits，键 "腿.关节"）
                lo, hi = c.joint_limits.get("%s.%s" % pairs[i], (-1e9, 1e9))
                target_pos[i] = max(float(lo), min(float(hi), target))
                kp[i] = self._leg_kp(c.leg_kp)
                kd[i] = c.leg_kd
            else:
                # 限幅 3：轮速上限（契约 safety.max_wheel_vel；04 的 max_ang_vel 只是预留别名）
                target_vel[i] = max(-self._max_wheel_vel, min(self._max_wheel_vel, offset))
                kp[i] = 0.0
                kd[i] = c.wheel_kd

        sent = self.bus.write(target_pos, target_vel, kp, kd)
        if sent != c.action_dim:
            self.holding = True
            self._latch = "发送失败 %d/%d 帧" % (sent, c.action_dim)
            self.command = [0.0, 0.0, 0.0]
            self._last_wheel_target = [0.0, 0.0, 0.0, 0.0]
            self.bus.write(list(reading.pos), [0.0] * c.action_dim,
                           [0.0] * c.action_dim, [self.safety.damp_kd] * c.action_dim)
        else:
            self.last_action = list(action)   # P2：未生效的动作不能进下一帧观测
            # 实际生效的轮速目标（已限幅），下一帧作为观测 [342,346)
            self._last_wheel_target = list(target_vel[12:16])
        # 第 9 轮 P2：本帧只发出去一部分时，实物已在阻尼，CSV 不能还写 RUN/50。
        phase_out = PHASE_HOLD if self.holding else PHASE_RUN
        kp_out = 0.0 if self.holding else (kp[0] if kp else 0.0)
        return StepResult(
            self.step_index, phase_out, len(obs), action, target_pos, target_vel,
            max(abs(v) for v in obs) if obs else 0.0,
            sum(obs) / len(obs) if obs else 0.0,
            kp_out, (self._latch if self.holding else self.safety.last_warning),
        )

    # ------------------------------------------------------------------ 运行
    def run(self, steps: int, realtime: bool = False, every: int = 50, printer=print, logger=None, guard=None):
        self._wall = bool(realtime)
        deadline = time.monotonic()
        for _ in range(steps):
            if realtime:
                deadline += self._dt
                now = time.monotonic()
                sleep = deadline - now
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    # overrun：不补眠，否则连续空转追赶会把抖动放大
                    deadline = now
            result = self.step()
            if guard is not None:
                # 周期性的"环外检查"（母线电压等）：返回非空字符串即锁存停机
                reason = guard()
                if reason:
                    if not self.holding or reason != self._latch:
                        printer("[保护] " + reason)
                    self.holding = True
                    # 第 4 轮：不可恢复原因不被降级；guard 原因本身不可恢复
                    if not self._latch or self._recoverable(self._latch):
                        self._latch = reason
                    self._ok_streak = 0
                    self.command = [0.0, 0.0, 0.0]
            if logger is not None:
                try:
                    from logger import make_row

                    reading = self.last_reading
                    if reading is None:
                        # 第 10 轮 P2：使能后首帧 read 就抛异常时，CSV 不能只剩表头
                        from types import SimpleNamespace as _NS

                        n_act = self.contract.action_dim
                        reading = _NS(
                            pos=list(result.target_pos) or [0.0] * n_act,
                            vel=[0.0] * n_act,
                            torque=[0.0] * n_act,
                            temperature=[0.0] * n_act)
                    state = self.last_state
                    if state is None:
                        # 第 9 轮 P1：首帧 _step 就抛异常时没有观测，给安全默认值，
                        # 否则 make_row 的 AttributeError 会穿出 run()（HOLD 不落日志）。
                        from types import SimpleNamespace

                        state = SimpleNamespace(projected_gravity=[0.0, 0.0, -1.0],
                                                gyro=[0.0, 0.0, 0.0])
                    logger.log(make_row(result, reading, state,
                                        self.command, result.kp_leg))
                except Exception as exc:  # noqa: BLE001
                    printer("[日志] 写行失败（%s），继续运行" % exc)
            if every and result.index % every == 0:
                printer(self.format(result))
        return self.step_index

    # ------------------------------------------------------------------ 打印
    def format(self, r: StepResult) -> str:
        legs = " ".join("%+.2f" % v for v in r.target_pos[0:12])
        wheel = " ".join("%+.2f" % v for v in r.target_vel[12:16])
        flag = (" [%s]" % r.safety) if r.safety else ""
        return "#%03d %-5s kp=%.1f obs=%d 腿目标[%s] 轮速[%s]%s" % (
            r.index, r.phase, r.kp_leg, r.obs_dim, legs, wheel, flag,
        )
