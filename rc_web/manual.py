"""手动控制：传统姿态控制（移植自仓库二 ik_real/sim2real_control_api.py 的 wheel 模式）。

仓库二原实现（05_software/real/ik_real/sim2real_control_api.py）的 wheel 模式做两件事：
  1. 轮子：差速——左 = (vx - 0.5*轮距*yaw) / 轮半径，右 = (vx + 0.5*轮距*yaw) / 轮半径，限幅
  2. 腿：姿态保持——按机身高度查表得到 hip/knee，再叠 roll/pitch 修正和 vy 侧倾

移植到新狗（16DOF 轮足）的差异：
  * 轮距/半径/轮速上限用新狗标定表（04_calibration_template.yaml）的值
  * 腿部站姿用新狗契约的 default_dof_pos（前腿 thigh +0.698 / calf -1.082，后腿镜像），
    不用仓库二的高度表——两者关节定义、轮半径都不一样，混用会算错
  * 新狗当前没有可用 IMU（StaticImu 占位），roll/pitch 修正留了接口，未启用时修正恒为 0
  * 速度平滑沿用仓库二的做法：alpha = min(dt*3, 1)
"""

from __future__ import annotations

from typing import List, Tuple


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class ManualController:
    """遥控 -> 轮速差速（腿由 DogLink 保持默认姿态）。"""

    def __init__(
        self,
        wheel_radius: float,
        wheel_separation: float,
        max_wheel_rads: float = 9.0,
        max_vx: float = 0.8,
        max_vy: float = 0.3,
        max_yaw: float = 0.5,
        smooth_rate: float = 3.0,
    ) -> None:
        self.radius = float(wheel_radius)
        self.track = float(wheel_separation)
        self.max_wheel_rads = float(max_wheel_rads)
        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_yaw = float(max_yaw)
        self.smooth_rate = float(smooth_rate)

        self._cmd = [0.0, 0.0, 0.0]          # vx, vy, yaw（限幅后）
        self._smooth = [0.0, 0.0, 0.0]       # 平滑后的 vx, vy, yaw

    # ------------------------------------------------------------------ 指令
    def set_command(self, vx: float, vy: float, yaw: float) -> None:
        self._cmd = [
            _clip(float(vx), -self.max_vx, self.max_vx),
            _clip(float(vy), -self.max_vy, self.max_vy),
            _clip(float(yaw), -self.max_yaw, self.max_yaw),
        ]

    def update(self, dt: float) -> Tuple[float, float, float]:
        """按仓库二同样的 alpha = min(dt*3, 1) 平滑，返回 (vx, vy, yaw)。"""
        alpha = min(max(float(dt), 0.0) * self.smooth_rate, 1.0)
        for i in range(3):
            self._smooth[i] += alpha * (self._cmd[i] - self._smooth[i])
        return self._smooth[0], self._smooth[1], self._smooth[2]

    def reset(self) -> None:
        self._cmd = [0.0, 0.0, 0.0]
        self._smooth = [0.0, 0.0, 0.0]

    # ------------------------------------------------------------------ 差速
    def wheel_speeds(self, vx: float, yaw: float) -> Tuple[float, float]:
        """左/右轮目标角速度（rad/s），与仓库二 _differential_drive 一致。"""
        if self.radius <= 0:
            return 0.0, 0.0
        left = (vx - 0.5 * self.track * yaw) / self.radius
        right = (vx + 0.5 * self.track * yaw) / self.radius
        return (
            _clip(left, -self.max_wheel_rads, self.max_wheel_rads),
            _clip(right, -self.max_wheel_rads, self.max_wheel_rads),
        )

    # ------------------------------------------------------------------ 腿姿态（预留）
    def posture_targets(
        self,
        default_pos: List[float],
        rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        vy: float = 0.0,
        kp_roll: float = 0.5,
        kp_pitch: float = 0.5,
    ) -> List[float]:
        """腿姿态保持：默认站姿 + roll/pitch/vy 修正（对应仓库二 _posture_control）。

        新狗目前没有可用 IMU，rpy 默认 (0,0,0) -> 修正为 0，等价于直接保持默认站姿。
        以后 IMU 接上，把 rpy 传进来即可生效。
        """
        out = list(default_pos)
        roll_corr = -kp_roll * float(rpy[0])
        pitch_corr = -kp_pitch * float(rpy[1])
        lateral_lean = 0.3 * float(vy)
        # 关节顺序（契约）：FR,FL,RR,RL × (hip,thigh,calf) + 轮
        for leg_index in range(4):
            base = leg_index * 3
            side = 1.0 if leg_index in (1, 3) else -1.0   # FL(1) / RL(3) 是左
            out[base + 0] = _clip(out[base + 0] + side * roll_corr + lateral_lean, -0.5, 0.5)
            out[base + 1] = _clip(out[base + 1] + pitch_corr, -2.3, 2.6)
            out[base + 2] = _clip(out[base + 2], -2.73, 2.62)
        return out