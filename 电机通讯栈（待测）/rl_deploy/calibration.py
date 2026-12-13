"""标定表加载器：把 `04_calibration_template.yaml` 变成代码能用的对象。

为什么需要这一层（象限 III-1）：之前 49 个标定值只写在文档里，全仓没有一个
`import yaml`，所谓"填表就生效"并不成立。这里补齐"槽"：值从 YAML 读出来、
按**契约关节顺序**重排、做自检、把未验证项列成门禁清单。

三条原则：
  1. 顺序**只认契约**：YAML 里是 FL,FR,RL,RR，动作顺序是 FR,FL,RR,RL，必须显式映射，
     否则靠 `ids.index()` 之类的隐式顺序会在真机上错位（象限 III-8）。
  2. 值/验证分离：`verified: false` 的值照常加载（可用于 dry_run / 训练），
     但 `blockers()` 会把它列出来，`run_demo` 只有在 `--force-unverified` 时才允许使能。
  3. 缺口显式报错：多总线（can0+can1）目前只支持单总线（象限 II-1），
     使用 `require_single_bus()` 时**不静默丢掉 can1**，而是抛 `CalibrationError` 说明还没实现。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise ImportError("需要 PyYAML：pip install pyyaml") from exc

from contract import Contract

LEG_ALIAS = {
    "fl": "FL", "fr": "FR", "rl": "RL", "rr": "RR",
    "front_left": "FL", "front_right": "FR",
    "rear_left": "RL", "rear_right": "RR",
}
JOINT_ALIAS = {
    "hip": "hip", "abduction": "hip",
    "hip_abduction": "hip", "hip_pitch": "thigh",
    "thigh": "thigh", "pitch": "thigh",
    "calf": "calf", "knee": "calf",
    "wheel": "wheel",
}
DEFAULT_TEMPLATE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "04_calibration_template.yaml",
)


def _finite_positive(v) -> bool:
    """限幅类参数：必须有限且 > 0（0/NaN/负值都会让电机"软脚"或半途写坏）。"""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > 0.0


class CalibrationError(RuntimeError):    pass


def normalize_joint(name: str) -> str:
    """'fl_hip' / 'FL.hip' / 'fl-hip' / 'front_left_hip' → 'FL.hip'。"""
    text = str(name).strip().lower()
    for sep in (".", "-", " "):
        text = text.replace(sep, "_")
    # 长前缀优先：front_left_hip 必须命中 front_left，而不是 fl 之外的 "front"
    for leg_key in sorted(LEG_ALIAS, key=len, reverse=True):
        prefix = leg_key + "_"
        if text.startswith(prefix):
            joint = JOINT_ALIAS.get(text[len(prefix):])
            if joint is not None:
                return "%s.%s" % (LEG_ALIAS[leg_key], joint)
            raise CalibrationError(
                "关节名 %r 的关节部分不认识（可用 hip/thigh/calf/wheel）" % (name,)
            )
    raise CalibrationError(
        "关节名 %r 无法解析（期望 腿_关节，如 fl_hip / front_left_hip）" % (name,)
    )


@dataclass
class MotorEntry:
    joint: str          # 规范化名，如 FR.hip
    bus: str            # can0 / can1
    id: int
    direction: int      # +1 / -1
    zero_offset: float
    is_wheel: bool
    verified: bool
    model: str = "rs-03"  # rs-03 / rs-02（混装时轮子常用 rs-02）
    raw: Dict = field(default_factory=dict)


class Calibration:
    """一台机器人的档案。构造用 `Calibration.load(path)`。"""

    def __init__(self, data: Dict, path: str) -> None:
        self.path = path
        self.data = data
        self.meta: Dict = data.get("meta", {}) or {}
        self.robot: Dict = data.get("robot", {}) or {}
        self.can: Dict = data.get("can", {}) or {}
        self.control: Dict = data.get("control", {}) or {}
        self.limits: Dict = data.get("limits", {}) or {}
        self.safety: Dict = data.get("safety", {}) or {}
        self.action: Dict = data.get("action", {}) or {}
        self.pending: List[Dict] = data.get("pending", []) or []
        self.motors: List[MotorEntry] = self._parse_motors(data.get("motors") or [])
        self._validate()

    # ------------------------------------------------------------------ 构造
    @classmethod
    def load(cls, path: str = "") -> "Calibration":
        path = path or DEFAULT_TEMPLATE
        if not os.path.exists(path):
            raise CalibrationError("标定表不存在：%s" % path)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(data, path)

    def _parse_motors(self, raw: List[Dict]) -> List[MotorEntry]:
        entries: List[MotorEntry] = []
        for item in raw:
            if not isinstance(item, dict) or "joint" not in item:
                raise CalibrationError("motors 条目缺 joint 字段：%r" % (item,))
            if "model" not in item:
                raise CalibrationError(
                    "motors 条目 %r 缺 model 字段（-03 或 rs-02）——缺省按 RS03 会算错量程"
                    % (item.get("joint"),)
                )
            entries.append(
                MotorEntry(
                    joint=normalize_joint(item["joint"]),
                    bus=str(item.get("bus", "can0")),
                    id=int(item.get("id", 0)),
                    direction=int(item.get("dir", item.get("direction", 1))),
                    zero_offset=float(item.get("zero_offset", 0.0)),
                    is_wheel=bool(item.get("is_wheel", False)),
                    verified=bool(item.get("verified", False)),
                    # model 必填：缺字段静默按 RS03 处理，会让 RS02 轮用错量程且不报错
                    model=str(item["model"]),
                    raw=item,
                )
            )
        return entries

    # ------------------------------------------------------------------ 自检
    def _validate(self) -> None:
        if len(self.motors) != 16:
            raise CalibrationError("motors 必须正好 16 条，实际 %d" % len(self.motors))
        names = [m.joint for m in self.motors]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise CalibrationError("关节名重复：%s" % sorted(dup))
        for m in self.motors:
            if m.direction not in (1, -1):
                raise CalibrationError("%s 的 dir 必须是 +1/-1，实际 %r" % (m.joint, m.direction))
            if not m.is_wheel and m.joint.endswith(".wheel"):
                m.is_wheel = True
            if not 1 <= int(m.id) <= 127:
                raise CalibrationError("%s 的 id=%d 超出 1..127" % (m.joint, m.id))
            # 型号只允许这两张量程表；写错型号 = 编码/解码全错，而且不会报错
            model = m.model.strip().lower().replace("rs0", "rs-0")
            if model in ("rs3", "rs-3"):
                model = "rs-03"
            elif model in ("rs2", "rs-2"):
                model = "rs-02"
            if model not in ("rs-03", "rs-02"):
                raise CalibrationError(
                    "%s 的 model 必须是 rs-03 或 rs-02，实际 %r" % (m.joint, m.model)
                )
            m.model = model
        # 型号与"腿/轮"必须自洽：RS02 只用于轮；写错会静默换错量程且不报错
        for m in self.motors:
            if m.model == "rs-02" and not m.is_wheel:
                raise CalibrationError("%s：model=rs-02 只用于轮关节（腿用 rs-03）" % m.joint)
        # 有 RS02 轮就必须给轮专用限幅，否则 torque_nm 会按标量写给 16 台（RS02 额定 17）
        prot = (self.limits or {}).get("protection") or {}
        wheel_t = prot.get("wheel_torque_nm")
        rs02_wheels = [m for m in self.motors if m.model == "rs-02" and m.is_wheel]
        if rs02_wheels and wheel_t is None:
            raise CalibrationError("有 RS02 轮就必须给 limits.protection.wheel_torque_nm（额定 17）")
        if wheel_t is not None:
            if float(wheel_t) > 17.0:
                raise CalibrationError("wheel_torque_nm=%.1f 超过 RS02 额定 17 N·m"
                                       % float(wheel_t))
            if float(wheel_t) <= 0:
                raise CalibrationError("wheel_torque_nm 必须 > 0")
        if prot.get("torque_nm") is not None:
            t = prot["torque_nm"]
            if isinstance(t, (list, tuple)):
                vals = list(t)
                if len(vals) != 16:
                    raise CalibrationError("torque_nm 列表必须 16 个值")
                bad = [v for v in vals if not _finite_positive(v)]
                if bad:
                    raise CalibrationError("torque_nm 列表含非法值（%r）：必须有限且 > 0" % (bad[:3],))
                if any(float(v) > 60.0 for v in vals):
                    raise CalibrationError("torque_nm 列表有值超过 RS03 峰值 60 N·m")
            else:
                if float(t) > 60.0:
                    raise CalibrationError("protection.torque_nm 超过 RS03 峰值 60 N·m")
                if not _finite_positive(t):
                    raise CalibrationError("protection.torque_nm 必须有限且 > 0（0 = 软脚）")
        speed = prot.get("speed_rads")
        if speed is not None:
            if not _finite_positive(speed):
                raise CalibrationError("protection.speed_rads 必须有限且 > 0（0 = 电机不动）")
        for m in self.motors:
            if not math.isfinite(float(m.zero_offset)):
                raise CalibrationError("%s 的 zero_offset 非有限值：%r" % (m.joint, m.zero_offset))
        # (bus, id) 必须唯一：同一总线上重复 ID 会让反馈被覆盖
        seen: Dict[Tuple[str, int], str] = {}
        for m in self.motors:
            key = (m.bus, m.id)
            if key in seen:
                raise CalibrationError(
                    "同一总线 %s 上 ID %d 重复（%s 与 %s）" % (m.bus, m.id, seen[key], m.joint)
                )
            seen[key] = m.joint

    # ------------------------------------------------------------------ 顺序
    def ordered(self, joint_order: List[str], leg_joint_names: List[str]) -> List[MotorEntry]:
        """按契约顺序返回 16 条。缺失/多余都报错，绝不静默补位。"""
        by_name = {m.joint: m for m in self.motors}
        want: List[str] = []
        for leg in joint_order:
            for jn in leg_joint_names:
                want.append("%s.%s" % (leg, jn))
        for leg in joint_order:
            want.append("%s.wheel" % leg)
        missing = [w for w in want if w not in by_name]
        extra = [n for n in by_name if n not in want]
        if missing or extra:
            raise CalibrationError(
                "标定表与契约关节对不上：缺 %s；多 %s" % (missing, extra)
            )
        return [by_name[w] for w in want]

    def ids(self, joint_order: List[str], leg_joint_names: List[str]) -> List[int]:
        return [m.id for m in self.ordered(joint_order, leg_joint_names)]

    def bus_map(self, joint_order: List[str], leg_joint_names: List[str]) -> List[str]:
        """按契约（动作）顺序返回 16 个总线名，与 MotorBus 的 bus_of 一一对应。"""
        return [m.bus for m in self.ordered(joint_order, leg_joint_names)]

    def buses(self) -> List[str]:
        return sorted({m.bus for m in self.motors})

    def require_single_bus(self) -> str:
        """兼容旧调用：返回唯一总线名；多总线已由 MotorBus 支持，本方法仅台架单线脚本使用。"""
        buses = self.buses()
        if len(buses) > 1:
            raise CalibrationError(
                "标定表用了多条总线 %s，而这个调用只接受单总线。\n"
                "  整机运行请用 run_demo.py --bus can1=dm:COM3,can2=dm:COM5（v0.9.0 起支持双总线）；"
                "台架单线可把 YAML 的 bus 临时改成 can1 或 can2 后重跑。" % buses
            )
        return buses[0]

    # ------------------------------------------------------------------ 覆盖契约
    def contract_overrides(self, joint_order: List[str], leg_joint_names: List[str]) -> Dict:
        """YAML → Contract 字段。只覆盖"值"，不改维度/顺序（那属于契约 JSON）。

        注意 action.scale / default_dof_pos 在 YAML 里是「motors 顺序」，
        而契约要的是「动作顺序」——两者不同（象限 III-8），必须按关节名重排。
        """
        entries = self.ordered(joint_order, leg_joint_names)
        yaml_idx = {m.joint: i for i, m in enumerate(self.motors)}
        scale = self.action.get("scale") or []
        if len(scale) != 16:
            raise CalibrationError("action.scale 必须是 16 个，实际 %d" % len(scale))
        default = self.action.get("default_dof_pos") or []
        if len(default) != 16:
            raise CalibrationError("action.default_dof_pos 必须是 16 个，实际 %d" % len(default))
        ctl = self.control
        # 控制增益/频率以契约为准：标定表只管 ID、方向、零位、编码量程。
        ignored = {k: ctl[k] for k in ("leg_kp", "leg_kd", "wheel_kd", "policy_hz") if k in ctl}
        if ignored:
            import sys
            print(
                "WARNING: 标定表里的 %s 已忽略（以 policy_contract.json 为准）"
                % ", ".join("%s=%s" % (k, v) for k, v in ignored.items()),
                file=sys.stderr,
            )
        ov: Dict = {
            "action_scale": [float(scale[yaml_idx[e.joint]]) for e in entries],
            # 关节系（与训练一致）：不掺 dir/zero，电机系映射由 MotorBus 在编解码边界做
            "default_dof_pos": [float(default[yaml_idx[e.joint]]) for e in entries],
        }
        # 机械行程 → 契约 joint_limits（键 "腿.关节"；右腿 FR/RR，左腿 FL/RL）
        jl = ((self.data.get("robot") or {}).get("joint_limits")) \
            or ((self.data.get("geometry") or {}).get("joint_limits")) or {}
        # 逐关节显式读取，不做任何整组推导：URDF 里 hip 是右/左分组，
        # thigh/calf 却是前/后分组，按 side 推导必然镜像 4 条腿。
        limits: Dict[str, List[float]] = {}
        missing: List[str] = []
        for leg in joint_order:
            for jn in leg_joint_names:
                key = "%s.%s" % (leg, jn)
                pair = jl.get(key)
                if pair and len(pair) == 2:
                    limits[key] = [float(pair[0]), float(pair[1])]
                else:
                    missing.append(key)
        self._missing_joint_limits = missing
        if limits and missing:
            raise ValueError(
                "标定表 joint_limits 只写了 %d/12 条腿关节限位，缺：%s。"
                "要么 12 条全写（FR/FL/RL/RR × hip/thigh/calf），要么整段删掉走契约默认。"
                % (len(limits), ",".join(missing)))
        if limits:
            ov["joint_limits"] = limits
        clip = (self.data.get("obs") or {}).get("clip")
        if clip:
            ov["clip_obs"] = float(clip)
        if self.safety:
            merged = dict(self.safety)
            ov["safety"] = merged
        return ov

    def joint_maps(self, joint_order, leg_joint_names):
        """动作顺序下的 (dir, zero_offset)，交给 MotorBus 做电机系↔关节系映射。"""
        entries = self.ordered(joint_order, leg_joint_names)
        return [int(e.direction) for e in entries], [float(e.zero_offset) for e in entries]

    def motor_models(self, joint_order: List[str], leg_joint_names: List[str]) -> List[str]:
        """动作顺序下每台电机的型号名（"rs-03" / "rs-02"），用于逐台选量程表。"""
        return [e.model for e in self.ordered(joint_order, leg_joint_names)]

    def encoding_limits(self):
        """MIT 五量程 → rs03_frame.Limits（不依赖 can_io 的类型，返回 dict）。"""
        enc = (self.limits or {}).get("encoding") or {}
        return {
            "pos": float(enc.get("pos", 12.57)),
            "vel": float(enc.get("vel", 20.0)),
            "torque": float(enc.get("torque", 60.0)),
            "kp": float(enc.get("kp", 5000.0)),
            "kd": float(enc.get("kd", 100.0)),
        }

    # ------------------------------------------------------------------ 门禁
    def blockers(self, joint_order: List[str], leg_joint_names: List[str],
                 models: Optional[List[str]] = None) -> List[str]:
        """返回会拦住真机的未验证项。

        models: 16 台的型号（与动作顺序一致）。混装时 04 的 encoding 表本来就不适用，
        此时不再用 encoding_verified 卡人（A 报告 P1-5）。

        返回"为什么现在不能使能"的清单。空列表 = 可以。
        """
        out: List[str] = []
        if not self.meta.get("verified", False):
            out.append("meta.verified = false（总开关未打开）")
        ordered = self.ordered(joint_order, leg_joint_names)
        # 总开关允许写在 meta 下；16 个关节全部 verified 时视为已打开（避免"永远过不了门禁"）
        all_done = bool(ordered) and all(m.verified for m in ordered)
        motor_flag = self.meta.get("motors_verified", self.data.get("motors_verified", False))
        if not (motor_flag or all_done):
            out.append("motors_verified = false（16 个关节未全部标定）")
        unverified = [m.joint for m in ordered if not m.verified]
        if unverified:
            out.append("%d 个关节 verified=false：%s" % (len(unverified), ",".join(unverified[:6]) + ("..." if len(unverified) > 6 else "")))
        if not (self.limits or {}).get("encoding_verified", False):
            mixed = models is not None and len(set(models)) > 1
            if not mixed:
                out.append("limits.encoding_verified = false（MIT 五量程未核对）")
        if not self.action.get("default_dof_pos_verified", False):
            out.append("action.default_dof_pos_verified = false（默认姿态未按关节系填好；不要乘 dir、不要加 zero）")
        # A 报告 P1-1：04 里这几个开关原来没人读，门禁看不见它们
        if not self.robot.get("stand_pose_verified", False):
            out.append("robot.stand_pose_verified = false（站高/默认姿态未在真机上确认）")
        if not self.can.get("expected_bus_load_verified", False):
            out.append("can.expected_bus_load_verified = false（总线负载未实测）")
        if not (self.limits or {}).get("protection_verified", False):
            out.append("limits.protection_verified = false（电机侧限幅未确认）")
        if not self.safety.get("imu_age_warn_verified", True):
            out.append("safety.imu_age_warn_verified = false（IMU 超时告警阈值未确认）")
        if not self.safety.get("min_bus_voltage_verified", False):
            out.append("safety.min_bus_voltage_verified = false（低压停机阈值未确认）")
        missing_limits = getattr(self, "_missing_joint_limits", [])
        if missing_limits:
            out.append("robot.joint_limits：缺 %d 条腿关节限位（%s）"
                       % (len(missing_limits), ",".join(missing_limits[:4])))
        if not (self.data.get("imu") or {}).get("verified", False):
            out.append("imu.verified = false（IMU 轴/符号未标定，陀螺仪与重力投影不可信）")
        return out

    def summary(self) -> str:
        return "%s | %s | %d 电机 | 总线 %s | profile=%s | verified=%s" % (
            os.path.basename(self.path),
            self.meta.get("name", "?"),
            len(self.motors),
            ",".join(self.buses()),
            self.meta.get("profile_status", "?"),
            self.meta.get("verified", False),
        )


def load(path: str = "") -> Calibration:
    return Calibration.load(path)


def apply_to_contract(contract: Contract, calib: Calibration) -> Contract:
    ov = calib.contract_overrides(contract.joint_order, contract.leg_joint_names)
    return contract.with_overrides(**ov)
