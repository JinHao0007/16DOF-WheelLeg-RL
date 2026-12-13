"""观测拼接：把「机器人状态 + 命令 + 上一帧动作」拼成契约要求的向量。

这里是 sim2real 里最容易出错、又最不容易被发现的一层：字段顺序错、缩放漏乘，
模型照常输出 16 个数，只是车会倒。所以：

  * 字段顺序**只**来自 contract.segments，代码里不出现 3 / 12 / 53 这类字面量；
  * 每个段的缩放写在契约 JSON 里，训练端改了这边改一处；
  * 拼完做 clip，并把 NaN 变成显式异常（NaN 流进网络会静默产生 NaN 动作）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from contract import Contract


@dataclass
class RobotState:
    """一帧机器人状态。角度单位全部是 rad、rad/s，力矩 N·m（关节端）。"""

    gyro: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    projected_gravity: List[float] = field(default_factory=lambda: [0.0, 0.0, -1.0])
    command: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    joint_pos: List[float] = field(default_factory=lambda: [0.0] * 16)
    joint_vel: List[float] = field(default_factory=lambda: [0.0] * 16)
    # U-346-Load-v3 末尾 20 维的来源：16 个电机有符号输出力矩 + 上一拍实际轮速目标
    motor_torque: List[float] = field(default_factory=lambda: [0.0] * 16)
    wheel_speed_target: List[float] = field(default_factory=lambda: [0.0] * 4)
    stamp: float = 0.0

    def copy(self) -> "RobotState":
        return RobotState(
            gyro=list(self.gyro),
            projected_gravity=list(self.projected_gravity),
            command=list(self.command),
            joint_pos=list(self.joint_pos),
            joint_vel=list(self.joint_vel),
            motor_torque=list(self.motor_torque),
            wheel_speed_target=list(self.wheel_speed_target),
            stamp=self.stamp,
        )


class ObsBuilder:
    """按契约拼 53 / 346 维观测。"""

    def __init__(self, contract: Contract) -> None:
        self.contract = contract
        self._default = contract.default_dof_pos
        self.obs_dim = contract.obs_dim
        self._warned = False
        # 训练端对力矩做了 8 Hz 递归低通；部署端按同一 alpha 复现，否则观测分布有偏
        self._tau_alpha = 0.0
        if contract.torque_lpf_hz:
            self._tau_alpha = 1.0 - math.exp(
                -2.0 * math.pi * contract.torque_lpf_hz / contract.policy_hz
            )
        self._tau_filtered: Optional[List[float]] = None

    # ------------------------------------------------------------------ 分段
    def _values(self, state: RobotState) -> Dict[str, List[float]]:
        """段名 → 原始值（未乘缩放）。新增段只改这里。"""
        leg_pos_rel = [
            state.joint_pos[i] - self._default[i] for i in range(len(self._default) - 4)
        ]
        torque = list(state.motor_torque)
        if len(torque) != 16:
            raise ValueError("motor_torque 长度 %d != 16" % len(torque))
        if self._tau_alpha > 0.0:
            if self._tau_filtered is None:
                self._tau_filtered = list(torque)
            else:
                a = self._tau_alpha
                self._tau_filtered = [
                    a * x + (1.0 - a) * y for x, y in zip(torque, self._tau_filtered)
                ]
            torque = list(self._tau_filtered)
        wheel_target = list(state.wheel_speed_target)
        if len(wheel_target) != 4:
            raise ValueError("wheel_speed_target 长度 %d != 4" % len(wheel_target))
        return {
            "base_ang_vel": list(state.gyro),
            "projected_gravity": list(state.projected_gravity),
            "command": list(state.command),
            "joint_pos_rel": leg_pos_rel,
            "joint_vel": list(state.joint_vel[: len(self._default) - 4]),
            "wheel_vel": list(state.joint_vel[len(self._default) - 4 :]),
            "last_action": list(getattr(state, "_last_action", [0.0] * 16)),
            "motor_torque_leg": torque[:12],
            "motor_torque_wheel": torque[12:],
            "wheel_speed_target": wheel_target,
        }

    # ------------------------------------------------------------------ 主入口
    def build(self, state: RobotState, last_action: List[float]) -> List[float]:
        values = self._values(state)
        values["last_action"] = list(last_action)

        # 感知段（height_scan 273）：真机没有 ODIN 点云前按契约的 perception_fill 填。
        obs: List[float] = (
            [0.0] * self.contract.base_dim
            + [self.contract.perception_fill] * self.contract.perception_dim
            + [0.0] * self.contract.tail_dim
        )
        for seg in list(self.contract.segments) + list(self.contract.tail_segments):
            src = values[seg.name]
            if len(src) != seg.size:
                raise ValueError(
                    "段 %s 长度 %d != 契约 %d" % (seg.name, len(src), seg.size)
                )
            for i, v in enumerate(src):
                x = v * seg.scale
                if seg.clip is not None:
                    x = max(-seg.clip, min(seg.clip, x))
                obs[seg.offset + i] = x

        # 感知段填充值由契约 perception_fill 决定：0.0=平地占位，1.0=训练侧 miss 哨兵。
        # 真机接上 ODIN 点云后，应把点云编码结果写进 [base_dim, base_dim+perception_dim)。

        limit = self.contract.clip_obs
        for i, v in enumerate(obs):
            if not math.isfinite(v):  # B2-18：Inf 会被 clip 掩盖，必须显式拒绝
                raise ValueError("观测第 %d 维非有限值 %r（检查 IMU / 反馈 / 除零）" % (i, v))
            if v > limit:
                obs[i] = limit
            elif v < -limit:
                obs[i] = -limit
        if len(obs) != self.obs_dim:
            raise AssertionError("观测维度 %d != %d" % (len(obs), self.obs_dim))

        # 归一化：只有"图里没做"且"确实给了统计量"时才在部署端做（象限 III-3）。
        # 图里做了（normalized_inside_graph=true）就绝不能再做一遍，否则等于训练分布漂移。
        if not self.contract.normalized_inside_graph:
            self._warn_normalizer_once()
            if self.contract.obs_mean is not None and self.contract.obs_std is not None:
                mean = self.contract.obs_mean
                std = self.contract.obs_std
                obs = [
                    (v - mean[i]) / (std[i] if std[i] else 1.0) for i, v in enumerate(obs)
                ]
        return obs

    def _warn_normalizer_once(self) -> None:
        if self._warned:
            return
        self._warned = True
        if self.contract.obs_mean is None:
            print(
                "[观测] 契约未提供 obs_mean/obs_std，按「不归一化」发送（等价于图里已归一化）。"
                "若训练端做过观测归一化，必须补上统计量——这一项错了不会报错，只会慢慢趴下。"
            )


def gravity_from_quat(w: float, x: float, y: float, z: float) -> List[float]:
    """四元数 → 机体系重力投影（z-up 约定，水平时 = [0,0,-1]）。"""
    # R^T * [0,0,-1]
    gx = -(2.0 * (x * z - w * y))
    gy = -(2.0 * (y * z + w * x))
    gz = -(w * w - x * x - y * y + z * z)
    norm = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
    return [gx / norm, gy / norm, gz / norm]
