"""策略输入输出契约（policy_contract.json 的 Python 侧）。

这个模块存在的唯一目的：把「模型吃进去的是什么、吐出来的是什么」变成可校验的
数据，而不是散落在代码里的魔法数字。

关键概念
--------
obs_dim   = base 段 + perception_dim + tail 段
            老狗 53 维时 perception_dim = 0；U-346-Load-v3 时 = 273（高度图），
            后面再接 20 维电机负载（16 力矩 + 4 轮速目标）。
action_dim= 16（腿 12 位置 + 轮 4 速度），由统一接口 A-16 固定。

约定
----
* 所有数组都是纯 list[float]，不引入 numpy（部署机 python 版本未知）。
* default_dof_pos / action_scale 的顺序 = 动作顺序（腿 0..11，轮 12..15），
  不是电机 ID 顺序，也不是 URDF 顺序。三者之间的换算放在 hardware 层。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

ACTION_DIM = 16
LEG_ACTION_DIM = 12


@dataclass(frozen=True)
class Segment:
    name: str
    offset: int
    size: int
    scale: float
    clip: Optional[float] = None  # 非空则逐元素再夹到 ±clip（如力矩/轮速目标 ±1）

    @property
    def end(self) -> int:
        return self.offset + self.size


def _flag_value(v, name: str) -> bool:
    """B2-17：YAML/JSON 里 "false" 是字符串，bool("false") 为 True —— 必须显式解析。"""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in (
        "true", "yes", "on", "1", "false", "no", "off", "0",
    ):
        return v.strip().lower() in ("true", "yes", "on", "1")
    raise ValueError("契约 %s=%r 不是布尔值（只接受 true/false）" % (name, v))


def _declared_flag(raw: dict, name: str) -> bool:
    """两个开关必须显式声明（顶层或 model 子字典），缺失直接报错而不是静默 False。"""
    model = raw.get("model") or {}
    if name in model:
        return _flag_value(model[name], name)
    if name in raw:
        return _flag_value(raw[name], name)
    raise ValueError("契约缺少显式声明 %s（顶层或 model 子字典）" % name)


def _normalize_safety(raw: dict) -> dict:
    """A2-06：04 里旧键 max_ang_vel 迁到 safety.max_wheel_vel，保留别名兼容但不允许两值打架。"""
    out = {k: float(v) for k, v in (raw or {}).items()}
    alias = out.pop("max_ang_vel", None)
    if alias is not None:
        if "max_wheel_vel" in out and abs(out["max_wheel_vel"] - alias) > 1e-9:
            raise ValueError(
                "safety.max_ang_vel=%.3f 与 max_wheel_vel=%.3f 不一致（只保留 max_wheel_vel）"
                % (alias, out["max_wheel_vel"])
            )
        out.setdefault("max_wheel_vel", alias)
    return out

@dataclass
class Contract:
    version: str
    policy_hz: float
    perception_dim: int
    clip_obs: float
    segments: List[Segment]
    joint_order: List[str]
    leg_joint_names: List[str]
    default_dof_pos: List[float]
    action_scale: List[float]
    leg_kp: float
    leg_kd: float
    wheel_kd: float
    command_limit: List[float]
    safety: Dict[str, float] = field(default_factory=dict)
    # 感知段之后、同一帧末尾的扩展字段（U-346-Load-v3：电机负载 20 维）。
    # 偏移量按整帧绝对值写，必须紧接 base+perception。
    tail_segments: List[Segment] = field(default_factory=list)
    # 力矩观测的训练侧 8 Hz 递归低通（None = 不再滤，直接用量测值）
    torque_lpf_hz: Optional[float] = None
    # 没有感知来源时 height_scan 的填充值（训练端缺测按 1.0 = miss，占位 0.0 = 平地）
    perception_fill: float = 0.0
    # 决定 A（用户 2026-12-10）：真机必须接 IMU；false 只用于无 IMU 台架，
    # 且必须同时给 --i-know-risk（见 run_demo）。loopback 不受此限。
    imu_required: bool = True
    startup: Dict[str, float] = field(default_factory=dict)
    model: Dict[str, object] = field(default_factory=dict)
    # 导出侧把缩放/归一化固化进图了？——必须与训练端一致，否则部署端会重复乘一次。
    # 这两个开关以前只有注释（象限 III-2/III-3），现在由 control_loop / obs_builder 真正消费。
    action_scale_inside_graph: bool = False
    normalized_inside_graph: bool = False
    obs_mean: Optional[List[float]] = None
    obs_std: Optional[List[float]] = None
    # 机械行程（来自 04 的 geometry.joint_limits），键 "FR.hip" / "RL.wheel"
    joint_limits: Dict[str, List[float]] = field(default_factory=dict)

    # ------------------------------------------------------------------ 维度
    @property
    def base_dim(self) -> int:
        return max(s.end for s in self.segments)

    @property
    def obs_dim(self) -> int:
        return self.base_dim + self.perception_dim + self.tail_dim

    @property
    def tail_dim(self) -> int:
        if not self.tail_segments:
            return 0
        return max(s.end for s in self.tail_segments) - (self.base_dim + self.perception_dim)

    @property
    def action_dim(self) -> int:
        return len(self.action_scale)

    def segment(self, name: str) -> Segment:
        for seg in self.segments:
            if seg.name == name:
                return seg
        raise KeyError("契约里没有 %s 段" % name)

    def joint_pairs(self) -> List[Tuple[str, str]]:
        """动作顺序 → [(腿, 关节)]，如 [('FR','hip'), ('FR','thigh'), ...]。

        与 `calibration.py` 的 `joint_order × leg_joint_names` 映射同源，
        避免两处各写一遍顺序（象限 III-8）。
        """
        pairs: List[Tuple[str, str]] = []
        for leg in self.joint_order:
            for jn in self.leg_joint_names:
                pairs.append((leg, jn))
        for leg in self.joint_order:
            pairs.append((leg, "wheel"))
        return pairs

    def with_overrides(self, **fields) -> "Contract":
        """返回覆盖了部分字段的新契约（标定表 → 契约用）。

        dict 型字段（safety/startup/model/joint_limits）做**合并**而不是整体替换，
        否则标定表只给一条 safety 就会把契约里其他安全阈值抹掉。
        """
        merged = dict(fields)
        for key in ("safety", "startup", "model", "joint_limits"):
            if isinstance(merged.get(key), dict):
                base = dict(getattr(self, key) or {})
                base.update(merged[key])
                merged[key] = base
        new = replace(self, **merged)
        problems = new.validate()
        if problems:
            raise ValueError("覆盖后契约自检失败：" + "；".join(problems))
        return new

    # ------------------------------------------------------------------ 校验
    def validate(self) -> List[str]:
        """返回问题列表；空列表表示契约自洽。"""
        problems: List[str] = []
        if self.action_dim != ACTION_DIM:
            problems.append("action_scale 长度 %d != 16" % self.action_dim)
        if len(self.default_dof_pos) != ACTION_DIM:
            problems.append("default_dof_pos 长度 %d != 16" % len(self.default_dof_pos))
        if self.joint_limits:
            # 位置控制的是 12 条腿；轮是速度控制（用 max_wheel_vel），不需要位置行程。
            need = {"%s.%s" % (leg, jn) for leg in self.joint_order for jn in self.leg_joint_names}
            missing = sorted(need - set(self.joint_limits))
            if missing:
                problems.append(
                    "joint_limits 缺 %d 条腿行程（%s）：缺键会静默变成 ±1e9"
                    % (len(missing), ",".join(missing[:4]))
                )
        if len(self.joint_order) * len(self.leg_joint_names) != LEG_ACTION_DIM:
            problems.append("joint_order × leg_joint_names 必须等于 12")
        # 段之间必须首尾相接、不重叠
        ordered = sorted(self.segments, key=lambda s: s.offset)
        expect = 0
        for seg in ordered:
            if seg.offset != expect:
                problems.append("%s 段起点 %d，期望 %d" % (seg.name, seg.offset, expect))
            expect = seg.end
        if self.perception_dim < 0:
            problems.append("perception_dim 不能为负")
        # tail 段必须紧接感知段、首尾相接，否则扩展字段会错位到高度图里
        if self.tail_segments:
            start = self.base_dim + self.perception_dim
            expect_tail = start
            for seg in sorted(self.tail_segments, key=lambda s: s.offset):
                if seg.offset != expect_tail:
                    problems.append(
                        "tail 段 %s 起点 %d，期望 %d" % (seg.name, seg.offset, expect_tail)
                    )
                expect_tail = seg.end
            if self.tail_dim <= 0:
                problems.append("tail 段长度必须为正")
        if self.torque_lpf_hz is not None and not (0 < self.torque_lpf_hz < self.policy_hz / 2):
            problems.append("torque_lpf_hz=%r 必须在 (0, policy_hz/2) 内" % self.torque_lpf_hz)
        if self.policy_hz <= 0:
            problems.append("policy_hz 必须为正")
        # B6-P1：NaN/Inf 会绕过原来的长度校验，最后在编码层被静默变 0 位，
        # 但 kp/kd 仍是正常值 → 关节被压向 0 rad。配置层直接拒绝。
        for name in ("leg_kp", "leg_kd", "wheel_kd", "policy_hz"):
            v = getattr(self, name)
            if not math.isfinite(v) or v < 0:
                problems.append("%s=%r 非法（必须为有限非负数）" % (name, v))
        for name in ("default_dof_pos", "action_scale", "command_limit"):
            vals = getattr(self, name)
            bad = [i for i, x in enumerate(vals) if not math.isfinite(x)]
            if bad:
                problems.append("%s 含非有限值（索引 %s）" % (name, bad[:4]))
        # 归一化统计量：要么不给（图里已归一化），要么与 obs_dim 等长
        if self.obs_mean is not None and len(self.obs_mean) != self.obs_dim:
            problems.append("obs_mean 长度 %d != obs_dim %d" % (len(self.obs_mean), self.obs_dim))
        if self.obs_std is not None and len(self.obs_std) != self.obs_dim:
            problems.append("obs_std 长度 %d != obs_dim %d" % (len(self.obs_std), self.obs_dim))
        if self.obs_mean is not None and self.obs_std is None:
            problems.append("给了 obs_mean 却没给 obs_std")
        if self.normalized_inside_graph and self.obs_mean is not None:
            problems.append("normalized_inside_graph=true 时不应再给 obs_mean（会重复归一化）")
        return problems

    # ------------------------------------------------------------------ 构造
    @classmethod
    def load(cls, path: str) -> "Contract":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        raw_safety = dict(raw.get("safety") or {})
        imu_required = _flag_value(
            raw_safety.pop("imu_required", raw.get("imu_required", True)), "imu_required"
        )
        contract = cls(
            version=raw.get("version", "unknown"),
            policy_hz=float(raw["policy_hz"]),
            perception_dim=int(raw.get("perception_dim", 0)),
            clip_obs=float(raw.get("clip_obs", 100.0)),
            segments=[Segment(**s) for s in raw["segments"]],
            joint_order=list(raw["joint_order"]),
            leg_joint_names=list(raw["leg_joint_names"]),
            default_dof_pos=[float(x) for x in raw["default_dof_pos"]],
            action_scale=[float(x) for x in raw["action_scale"]],
            leg_kp=float(raw["leg_kp"]),
            leg_kd=float(raw["leg_kd"]),
            wheel_kd=float(raw["wheel_kd"]),
            command_limit=[float(x) for x in raw.get("command_limit", [0.9, 0.5, 0.85])],
            safety=_normalize_safety(raw_safety),
            tail_segments=[Segment(**s) for s in raw.get("tail", [])],
            torque_lpf_hz=(
                float(raw["torque_lpf_hz"]) if raw.get("torque_lpf_hz") is not None else None
            ),
            perception_fill=float(raw.get("perception_fill", 0.0)),
            imu_required=imu_required,
            startup={k: float(v) for k, v in raw.get("startup", {}).items()},
            model=dict(raw.get("model", {})),
            action_scale_inside_graph=_declared_flag(raw, "action_scale_inside_graph"),
            normalized_inside_graph=_declared_flag(raw, "normalized_inside_graph"),
            obs_mean=[float(x) for x in raw["obs_mean"]] if raw.get("obs_mean") else None,
            obs_std=[float(x) for x in raw["obs_std"]] if raw.get("obs_std") else None,
        )
        problems = contract.validate()
        if problems:
            raise ValueError("契约自检失败：" + "；".join(problems))
        return contract

    def summary(self) -> str:
        return (
            "contract %s | obs=%d (base %d + perception %d + tail %d) | action=%d | %g Hz"
            % (
                self.version,
                self.obs_dim,
                self.base_dim,
                self.perception_dim,
                self.tail_dim,
                self.action_dim,
                self.policy_hz,
            )
        )


def default_contract_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy_contract.json")
