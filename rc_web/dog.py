"""新狗（16DOF 轮足）链路层：把仓库一的电机通讯栈包成页面能用的对象。

依赖仓库一原有模块（不修改它们）：
    rl_deploy/calibration.py   标定表（04_calibration_template.yaml）
    rl_deploy/contract.py      策略契约（policy_contract.json）
    rl_deploy/hardware.py      MotorBus：16 关节 MIT 读写
    can_io/python/rs03_frame.py 帧编解码（Comm / Param / encode_*）

本文件只做三件事：
    1) 按标定表 + 契约建立双总线（can1 前腿 / can2 后腿）与 16 个关节
    2) "确认指令"在线检测：逐台读 0x7019（机械位置），有应答 = 在线
    3) 单台使能 / 失能 / 调角，以及整机遥控驱动（轮速 + 腿保位）
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import stack  # noqa: E402

# 电机通讯栈目录：只读调用它的模块（不修改栈里的任何文件）
STACK_DIR = stack.find_stack_dir()
stack.add_to_syspath(STACK_DIR)

import yaml  # noqa: E402

from calibration import Calibration  # noqa: E402
from contract import Contract, default_contract_path  # noqa: E402
from hardware import MotorBus  # noqa: E402
from manual import ManualController  # noqa: E402
from rs03_frame import (  # noqa: E402
    MODELS,
    Param,
    encode_enable,
    encode_mit,
    encode_stop,
)

# 页面显示顺序（用户要求：两行，每行 8 个）
#   第一行 = 前腿（前左 4 + 前右 4）
#   第二行 = 后腿（后左 4 + 后右 4）
ROW_FRONT = [("FL", "hip"), ("FL", "thigh"), ("FL", "calf"), ("FL", "wheel"),
             ("FR", "hip"), ("FR", "thigh"), ("FR", "calf"), ("FR", "wheel")]
ROW_REAR = [("RL", "hip"), ("RL", "thigh"), ("RL", "calf"), ("RL", "wheel"),
            ("RR", "hip"), ("RR", "thigh"), ("RR", "calf"), ("RR", "wheel")]
DISPLAY_ORDER = ROW_FRONT + ROW_REAR

LEG_CN = {"FL": "前左", "FR": "前右", "RL": "后左", "RR": "后右"}
JOINT_CN = {"hip": "髋外展关节", "thigh": "髋俯仰关节", "calf": "膝关节", "wheel": "轮"}


def cn_name(leg: str, joint: str) -> str:
    return "%s%s电机" % (LEG_CN.get(leg, leg), JOINT_CN.get(joint, joint))


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass
class JointInfo:
    index: int          # MotorBus 索引（契约/动作顺序）
    joint: str          # 规范化名，如 FL.hip
    display: str        # 页面显示顺序 0..15
    name_cn: str
    bus: str            # can1 / can2
    bus_index: int
    mid: int            # CAN ID
    is_wheel: bool
    model: str
    direction: int
    zero_offset: float
    limit: List[float] = field(default_factory=lambda: [-12.57, 12.57])


class DogLink:
    """16 关节链路。所有对外方法都是线程安全的（外部用 lock 包一层）。"""

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        robot = cfg.get("robot", {}) or {}
        # 允许在 config 里显式指定栈目录；没填就用自动探测到的 STACK_DIR
        self.stack_dir = stack.find_stack_dir(str(robot.get("stack_dir", "") or ""))
        self.calib_path = stack.resolve_path(
            self.stack_dir,
            str(robot.get("calibration", "04_calibration_template.yaml")),
        )
        self.contract_path = stack.resolve_path(
            self.stack_dir,
            str(robot.get("contract", "") or default_contract_path()),
        )

        self.calib = Calibration.load(self.calib_path)
        self.contract = Contract.load(self.contract_path)

        # 总线：config 里的 can1/can2 → 两条 spec
        self.bus_specs_cfg: Dict[str, str] = dict(robot.get("buses") or {})
        self.bus_names: List[str] = list(self.bus_specs_cfg.keys()) or ["can1", "can2"]
        specs = [self.bus_specs_cfg.get(n, "loopback") for n in self.bus_names]

        ids = self.calib.ids(self.contract.joint_order, self.contract.leg_joint_names)
        direction, zero = self.calib.joint_maps(self.contract.joint_order, self.contract.leg_joint_names)
        bus_map = self.calib.bus_map(self.contract.joint_order, self.contract.leg_joint_names)
        bus_of = [self.bus_names.index(b) if b in self.bus_names else 0 for b in bus_map]
        models = self.calib.motor_models(self.contract.joint_order, self.contract.leg_joint_names)
        limits = [MODELS[m] for m in models]

        self.bus = MotorBus(
            specs,
            ids=ids,
            direction=direction,
            zero_offset=zero,
            bus_of=bus_of,
            limits=limits,
        )

        # 关节元数据：MotorBus 索引 → 信息
        entries = self.calib.ordered(self.contract.joint_order, self.contract.leg_joint_names)
        self.joints: List[JointInfo] = []
        self.by_joint: Dict[str, JointInfo] = {}
        self.by_display: Dict[int, JointInfo] = {}
        joint_limits = ((self.calib.robot or {}).get("joint_limits") or {})
        for i, entry in enumerate(entries):
            leg, joint = entry.joint.split(".", 1)
            lim = joint_limits.get(entry.joint)
            if lim is None and joint == "wheel":
                lim = [-float((self.cfg.get("drive") or {}).get("max_wheel_rads", 9.0)),
                       float((self.cfg.get("drive") or {}).get("max_wheel_rads", 9.0))]
            info = JointInfo(
                index=i,
                joint=entry.joint,
                display=-1,
                name_cn=cn_name(leg, joint),
                bus=entry.bus,
                bus_index=bus_of[i],
                mid=entry.id,
                is_wheel=entry.is_wheel,
                model=entry.model,
                direction=entry.direction,
                zero_offset=entry.zero_offset,
                limit=list(lim) if lim else [-12.57, 12.57],
            )
            self.joints.append(info)
            self.by_joint[entry.joint] = info

        # 显示顺序 → MotorBus 索引
        for d, (leg, joint) in enumerate(DISPLAY_ORDER):
            key = "%s.%s" % (leg, joint)
            info = self.by_joint.get(key)
            if info is not None:
                info.display = d
                self.by_display[d] = info

        # 运行状态
        self.lock = threading.RLock()
        self.opened = False
        self.open_error = ""
        self.scan_result: Dict[str, Dict] = {}      # joint → {online, error, at}
        self.scan_time = 0.0
        self.scanning = False
        self.enabled = [False] * 16                 # 单台使能
        self.targets = [0.0] * 16                   # 关节系目标（腿角度 rad / 轮速 rad/s）
        self.sent = [0.0] * 16
        self.enable_time = 0.0
        self.drive_enabled = False
        self.drive_cmd = {"vx": 0.0, "yaw": 0.0, "active": False}
        self.estop = False
        self.estop_source = ""          # 谁触发的急停：remote / web
        self.reading = None
        self.loop_hz = float((cfg.get("drive") or {}).get("loop_hz", 50.0))
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        # 控制模式：rl = RL 接管（摇杆 -> 策略速度）；manual = 手动控制（传统姿态控制）
        self.mode = "rl"
        self.mode_source = "web"          # web = 网页点的；remote = 遥控器拨杆拨的
        rc = cfg.get("remote") or {}
        self.mode_switch_channel = int(rc.get("mode_switch_channel", 0) or 0)
        self.mode_switch_manual_level = str(rc.get("mode_switch_manual_level", "high")).strip().lower()
        self.mode_switch_debounce = max(int(rc.get("mode_switch_debounce", 3)), 1)
        self.manual = ManualController(
            wheel_radius=float((self.calib.robot or {}).get("wheel_radius_m", 0.08394)),
            wheel_separation=float((self.calib.robot or {}).get("wheel_separation_m", 0.45389)),
            max_wheel_rads=float((cfg.get("drive") or {}).get("max_wheel_rads", 9.0)),
            max_vx=float(rc.get("max_vx", 0.8)),
            max_vy=float(rc.get("max_vy", 0.3)),
            max_yaw=float(rc.get("max_yaw_rate", 0.5)),
        )

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> None:
        try:
            self.bus.open()
            self.opened = True
            self.open_error = ""
        except Exception as exc:  # noqa: BLE001
            self.opened = False
            self.open_error = "%s: %s" % (type(exc).__name__, exc)
            raise
        self.reading = self.bus.read()

    def close(self) -> None:
        self.stop_loop()
        try:
            self.estop_all()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.bus.close()
        except Exception:  # noqa: BLE001
            pass
        self.opened = False

    def start_loop(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dog-loop", daemon=True)
        self._thread.start()

    def stop_loop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    # ------------------------------------------------------------------ 主循环
    def _loop(self) -> None:
        period = 1.0 / self.loop_hz if self.loop_hz > 0 else 0.02
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self._step()
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.open_error = "控制循环异常：%s: %s" % (type(exc).__name__, exc)
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                time.sleep(dt)

    def _step(self) -> None:
        with self.lock:
            if not self.opened or self.estop:
                if self.reading is None and self.opened:
                    self.reading = self.bus.read()
                return
            self.reading = self.bus.read()
            ramp = 1.0
            ramp_s = float((self.cfg.get("drive") or {}).get("ramp_s", 1.0))
            if ramp_s > 0 and self.enable_time:
                ramp = _clip((time.monotonic() - self.enable_time) / ramp_s, 0.0, 1.0)
            leg_kp = float((self.cfg.get("drive") or {}).get("leg_kp", 50.0))
            leg_kd = float((self.cfg.get("drive") or {}).get("leg_kd", 1.5))
            wheel_kd = float((self.cfg.get("drive") or {}).get("wheel_kd", 1.0))
            max_step = float((self.cfg.get("drive") or {}).get("max_step_rad", 0.02))

            for i, info in enumerate(self.joints):
                if not self.enabled[i]:
                    continue
                if info.is_wheel:
                    pos_cmd, vel_cmd = 0.0, self.targets[i]
                    kp, kd = 0.0, wheel_kd
                else:
                    goal = self.targets[i]
                    delta = goal - self.sent[i]
                    if abs(delta) > max_step:
                        delta = math.copysign(max_step, delta)
                    self.sent[i] += delta
                    pos_cmd, vel_cmd = self.sent[i], 0.0
                    kp, kd = leg_kp * ramp, leg_kd
                d, z = info.direction, info.zero_offset
                ext_id, data = encode_mit(
                    d * pos_cmd + z, d * vel_cmd, kp, kd, 0.0, info.mid,
                    self.bus._limits[i],
                )
                self.bus._send(i, ext_id, data)

    # ------------------------------------------------------------------ 扫描
    def scan(self, timeout: float = 0.08) -> Dict[str, Dict]:
        """逐台发"确认指令"（读 0x7019 机械位置），有应答 = 在线。

        每台单独持锁（最多 timeout 毫秒），避免和控制循环长时间抢锁：
        整整 1.3 秒占着锁会让 MIT 保持帧断掉，正在保位的电机可能因超时停机。
        """
        with self.lock:
            self.scanning = True
        result: Dict[str, Dict] = {}
        try:
            for info in self.joints:
                online = False
                err = ""
                with self.lock:
                    if not self.opened:
                        result[info.joint] = {
                            "online": False,
                            "error": "总线未打开：%s" % (self.open_error or "未知"),
                        }
                        self.scan_result = dict(result)
                        continue
                    try:
                        val = self.bus.read_param(
                            info.mid, Param.MECH_POS, timeout=timeout,
                            kind="f32", bus=info.bus_index,
                        )
                        online = val is not None
                        if not online:
                            err = "0x7019 无应答（CAN ID %d，总线 %s）" % (info.mid, info.bus)
                    except Exception as exc:  # noqa: BLE001
                        err = "%s: %s" % (type(exc).__name__, exc)
                result[info.joint] = {"online": online, "error": err}
                with self.lock:
                    self.scan_result = dict(result)
        finally:
            with self.lock:
                self.scan_time = time.time()
                self.scanning = False
                self.scan_result = dict(result)
        return result

    # ------------------------------------------------------------------ 单台控制
    def enable_joint(self, index: int) -> Dict:
        info = self.joints[index]
        with self.lock:
            if not self.opened:
                return {"ok": False, "error": "总线未打开：%s" % (self.open_error or "未知")}
            # 先清故障再使能（仓库一 probe 的做法）
            ext_id, data = encode_stop(info.mid, clear_fault=True)
            self.bus._send(index, ext_id, data)
            ext_id, data = encode_enable(info.mid, clear_fault=True)
            self.bus._send(index, ext_id, data)
            self.enabled[index] = True
            self.enable_time = time.monotonic()
            if info.is_wheel:
                self.targets[index] = 0.0
            else:
                cur = self.reading.pos[index] if self.reading else 0.0
                self.targets[index] = cur
                self.sent[index] = cur
            return {"ok": True}

    def disable_joint(self, index: int) -> Dict:
        info = self.joints[index]
        with self.lock:
            ext_id, data = encode_stop(info.mid, clear_fault=False)
            self.bus._send(index, ext_id, data)
            self.enabled[index] = False
            return {"ok": True}

    def jog_joint(self, index: int, value_deg: float) -> Dict:
        """腿：目标关节角（度）；轮：目标转速（rad/s，页面里用同样输入框但单位不同）。"""
        info = self.joints[index]
        with self.lock:
            if not self.enabled[index]:
                return {"ok": False, "error": "该电机未使能，先点「使能」"}
            if info.is_wheel:
                target = _clip(float(value_deg), info.limit[0], info.limit[1])
                unit = "rad/s"
            else:
                target = _clip(math.radians(float(value_deg)), info.limit[0], info.limit[1])
                unit = "rad"
            self.targets[index] = target
            return {"ok": True, "target": target, "unit": unit}

    def estop_all(self, source: str = "web") -> None:
        with self.lock:
            self.estop = True
            self.estop_source = str(source)
            for i, info in enumerate(self.joints):
                if not self.enabled[i]:
                    continue
                try:
                    ext_id, data = encode_stop(info.mid, clear_fault=False)
                    self.bus._send(i, ext_id, data)
                except Exception:  # noqa: BLE001
                    pass
                self.enabled[i] = False
            self.drive_enabled = False

    def reset_estop(self) -> None:
        with self.lock:
            self.estop = False
            self.estop_source = ""

    # ------------------------------------------------------------------ 遥控驱动
    def set_drive(self, enabled: bool) -> Dict:
        """整机遥控驱动开关：开启 = 使能全部 16 台，腿到默认姿态，轮按指令。"""
        with self.lock:
            if not self.opened:
                return {"ok": False, "error": "总线未打开：%s" % (self.open_error or "未知")}
            if not enabled:
                for i in range(16):
                    if self.enabled[i]:
                        ext_id, data = encode_stop(self.joints[i].mid, clear_fault=False)
                        self.bus._send(i, ext_id, data)
                self.enabled = [False] * 16
                self.drive_enabled = False
                return {"ok": True, "drive": False}

            # 开启：全部使能 + 腿到默认姿态
            default = self.contract.default_dof_pos
            for i, info in enumerate(self.joints):
                ext_id, data = encode_stop(info.mid, clear_fault=True)
                self.bus._send(i, ext_id, data)
                ext_id, data = encode_enable(info.mid, clear_fault=True)
                self.bus._send(i, ext_id, data)
                self.enabled[i] = True
                if info.is_wheel:
                    self.targets[i] = 0.0
                    self.sent[i] = 0.0
                else:
                    self.targets[i] = float(default[i])
                    cur = self.reading.pos[i] if self.reading else 0.0
                    self.sent[i] = cur
            self.enable_time = time.monotonic()
            self.estop = False
            self.drive_enabled = True
            return {"ok": True, "drive": True}

    def set_mode(self, mode: str, source: str = "web") -> Dict:
        """切换控制模式：rl（RL 接管）/ manual（手动控制）。"""
        mode = str(mode).strip().lower()
        if mode not in ("rl", "manual"):
            return {"ok": False, "error": "模式只能是 rl 或 manual"}
        with self.lock:
            if mode == "manual":
                if self.estop:
                    return {"ok": False, "error": "当前是急停状态，先点「解除急停」再切手动控制"}
                r = self.set_drive(True)
                if not r.get("ok"):
                    return r
            else:
                r = self.set_drive(False)
                if not r.get("ok"):
                    return r
            self.mode = mode
            self.mode_source = source
            return {"ok": True, "mode": mode, "source": source}

    def apply_remote(self, cmd) -> None:
        """手动控制模式：遥控 -> 轮速差速（腿保持默认姿态）。"""
        if self.mode != "manual" or not self.drive_enabled:
            return
        with self.lock:
            dt = 1.0 / self.loop_hz if self.loop_hz > 0 else 0.02
            self.manual.set_command(cmd.vx, cmd.vy, cmd.yaw)
            vx, vy, yaw = self.manual.update(dt)
            left, right = self.manual.wheel_speeds(vx, yaw)
            legs = self.manual.posture_targets(list(self.contract.default_dof_pos), vy=vy)
            for i, info in enumerate(self.joints):
                if info.is_wheel:
                    # FL/RL 是左轮，FR/RR 是右轮
                    self.targets[i] = left if info.joint.split(".")[0] in ("FL", "RL") else right
                else:
                    self.targets[i] = legs[i]
            self.drive_cmd = {"vx": cmd.vx, "yaw": cmd.yaw, "active": cmd.active}

    # ------------------------------------------------------------------ 状态
    def state(self) -> Dict:
        with self.lock:
            r = self.reading
            motors = []
            for info in self.joints:
                i = info.index
                sc = self.scan_result.get(info.joint)
                online = None
                err = ""
                if sc is not None:
                    online = bool(sc.get("online"))
                    err = sc.get("error", "")
                motors.append({
                    "index": i,
                    "display": info.display,
                    "joint": info.joint,
                    "name_cn": info.name_cn,
                    "bus": info.bus,
                    "mid": info.mid,
                    "is_wheel": info.is_wheel,
                    "model": info.model,
                    "direction": info.direction,
                    "zero_offset": info.zero_offset,
                    "limit": info.limit,
                    "enabled": self.enabled[i],
                    "online": online,
                    "error": err,
                    "pos_deg": round(math.degrees(r.pos[i]), 2) if r else 0.0,
                    "pos_rad": round(r.pos[i], 4) if r else 0.0,
                    "vel": round(r.vel[i], 3) if r else 0.0,
                    "target": round(self.targets[i], 4),
                    "target_deg": round(math.degrees(self.targets[i]), 2) if not info.is_wheel else round(self.targets[i], 3),
                    "temp": round(r.temperature[i], 1) if r else 0.0,
                    "torque": round(r.torque[i], 2) if r else 0.0,
                    "fault": int(r.faults[i]) if r else 0,
                    "age_steps": int(r.age_steps[i]) if r else 0,
                    "fresh": bool(r.fresh[i]) if r else False,
                })
            return {
                "opened": self.opened,
                "open_error": self.open_error,
                "calib": os.path.basename(self.calib_path),
                "calib_verified": bool((self.calib.meta or {}).get("verified", False)),
                "buses": [{"name": n, "spec": self.bus_specs_cfg.get(n, "")} for n in self.bus_names],
                "scanning": self.scanning,
                "scan_time": self.scan_time,
                "estop": self.estop,
                "drive": self.drive_enabled,
                "drive_cmd": self.drive_cmd,
                "mode": self.mode,
                "mode_source": self.mode_source,
                "bus_voltage": round(r.bus_voltage, 2) if r else 0.0,
                "motors": motors,
            }