"""安全层：决定"这一帧还能不能按策略走"。

原则：**策略是黑盒，安全必须是我们自己写的**。因此这里不做任何"模型看起来还行"
的判断，只看物理量：姿态、温度、反馈新鲜度、观测是否异常。

触发后的动作只有两种（都可配置）：
  HOLD   锁在当前姿态（kp=0, kd=阻尼），保持不动，等恢复
  STOP   直接下发停止帧，等人工介入
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from contract import Contract
from hardware import MotorReading, StaticImu
from obs_builder import RobotState


@dataclass
class SafetyVerdict:
    ok: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok


class SafetyMonitor:
    def __init__(self, contract: Contract, damp_kd: float = 2.5) -> None:
        self.contract = contract
        self.damp_kd = damp_kd
        self.max_tilt_z = float(contract.safety.get("max_tilt_z", -0.3))
        self.max_temperature = float(contract.safety.get("max_temperature", 100.0))
        # 反馈超时阈值（步数）：默认 25 步 = 50 Hz 下 500 ms（与文档/契约一致）。
        # 用"连续多少帧没收到"判定，而不是 fresh —— fresh 永不清零。
        self.max_age_steps = int(float(contract.safety.get("motor_timeout_steps", 25)))
        # 力矩无效果：|τ| 超过阈值却几乎不动 → 只记告警不停机（04 里默认关闭）
        self.no_effect_nm = float(contract.safety.get("no_effect_torque_nm", 8.0))
        self.no_effect_enabled = bool(contract.safety.get("no_effect_check_enabled", False))
        self._no_effect_steps = 0
        # B2-03：低压保护。04 的 safety.min_bus_voltage 之前没有任何代码消费。
        self.min_bus_voltage = float(contract.safety.get("min_bus_voltage", 0.0))
        # 电压数据超过 1.5 s 没刷新视为失效（guard 每 0.5 s 刷一次，留两次容错）；
        # 第 4 轮修正：原来 0.5 s 与 guard 的 1 s 周期打架，会在第 26 步误跳闸。
        self.max_voltage_age_steps = int(float(contract.policy_hz) * 1.5)
        self.last_warning = ""
        self.tripped = 0
        self.last_reason = ""

    def check(self, state: RobotState, reading: MotorReading) -> SafetyVerdict:
        self.last_warning = ""
        # 1) 姿态：projected_gravity.z **超过上限**即倾倒（-1 站直、0 侧躺）
        gz = state.projected_gravity[2]
        if gz > self.max_tilt_z:
            return self._trip("姿态异常 projected_gravity.z=%.2f > %.2f" % (gz, self.max_tilt_z))

        # 2) 母线电压：读不到 = 不知道是否欠压，直接停；低于阈值 = 欠压停（B2-03）
        # 读不到（=0）不在每帧判停：真总线的"启动时读不到/运行中读失败"由
        # run_demo 的启动门禁与电压 guard 负责（那里有 ID/总线上下文，能给出准确处置），
        # 这里只对"已知且偏低"的电压跳闸，否则 loopback/单测永远起不来。
        if self.min_bus_voltage > 0 and reading.bus_voltage > 0:
            age = getattr(reading, "bus_voltage_steps", 0)
            if age > self.max_voltage_age_steps:
                # P1（第 3 轮）：电压不刷新 = 欠压保护失效，必须跳闸而不是只告警
                return self._trip(
                    "母线电压 %.1fV 已 %d 步未刷新（>%d）"
                    % (reading.bus_voltage, age, self.max_voltage_age_steps)
                )
            if reading.bus_voltage < self.min_bus_voltage:
                return self._trip(
                    "母线欠压 %.1fV < %.1fV" % (reading.bus_voltage, self.min_bus_voltage)
                )

        # 2.5) 驱动器故障帧（Type 21）：过流/过压/欠压/编码器等，任一位即停
        faults = list(getattr(reading, "faults", []) or [])
        bad = [(i, f) for i, f in enumerate(faults) if f]
        if bad:
            return self._trip("电机故障 idx=%s bits=%s" % ([i for i, _ in bad][:6],
                                                          ["0x%02X" % f for _, f in bad][:6]))

        # 3) 温度
        hot = [i for i, t in enumerate(reading.temperature) if t > self.max_temperature]
        if hot:
            return self._trip("电机过热 idx=%s T=%.0f℃" % (hot, max(reading.temperature)))

        # 4) 反馈新鲜度：逐关节看"连续多少帧没收到"，而不是看一个永不清零的标志位
        age = list(getattr(reading, "age_steps", []) or [])
        if age:
            stale = [i for i, a in enumerate(age) if a >= self.max_age_steps]
            if len(stale) == len(age):
                return self._trip(
                    "所有电机反馈超时（连续 %d 步 >= %d）—— 总线未通或未使能"
                    % (max(age), self.max_age_steps)
                )
            if stale:
                return self._trip(
                    "电机反馈超时 idx=%s（最多 %d 步 >= %d）"
                    % (stale[:6], max(age), self.max_age_steps)
                )

        # 5) 数值
        for name, vec in (("joint_pos", state.joint_pos), ("command", state.command)):
            for i, v in enumerate(vec):
                if v != v or abs(v) > 1e6:
                    return self._trip("%s[%d] 非法值 %r" % (name, i, v))

        # 6) 力矩无效果（诊断）：施加大力矩却几乎不动，连续 1 s 记一条告警
        if self.no_effect_enabled and reading.torque and reading.vel:
            # 只看 12 条腿：轮子静止时力矩小、且本来就可以堵转
            stalled = any(
                abs(t) > self.no_effect_nm and abs(v) < 0.1
                for i, (t, v) in enumerate(zip(reading.torque, reading.vel))
                if i < 12
            )
            self._no_effect_steps = self._no_effect_steps + 1 if stalled else 0
            if self._no_effect_steps >= int(self.contract.policy_hz):
                self._no_effect_steps = 0
                self.last_warning = "力矩无效果：|τ|>%.1f N·m 但关节几乎不动" % self.no_effect_nm
        return SafetyVerdict(True)

    def _trip(self, reason: str) -> SafetyVerdict:
        self.tripped += 1
        self.last_reason = reason
        return SafetyVerdict(False, reason)


def damping_targets(reading: MotorReading, kd: float) -> List[List[float]]:
    """锁在当前位置：kp=0、只保留阻尼。返回 [pos, vel, kp, kd] 四个 16 维向量。"""
    pos = list(reading.pos)
    zeros = [0.0] * 16
    kp = [0.0] * 16
    kd_vec = [kd] * 16
    return [pos, zeros, kp, kd_vec]
