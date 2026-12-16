"""遥控器通道 → 机器人指令的映射（移植自仓库二 remote_uart_node.py 的 velocity 段）。

仓库二原始映射（docs/REMOTE_CONTROL_USAGE.md）：
    CH2  → cmd_vel.linear.x  (前后 vx，默认最大值 0.8 m/s，方向反转)
    CH4  → cmd_vel.linear.y  (左右 vy，默认最大值 0.3 m/s，不反转)
    CH1  → cmd_vel.angular.z (转向 yaw，默认最大值 0.5 rad/s，方向反转)
    CH7 HIGH → /safety/estop = true（连续 3 帧防抖，锁存）
    摇杆居中 → 发零速度（publish_inactive_zero）

移植差别：
  * 这里不发布 ROS 话题，而是产出 RemoteCommand 结构，直接给 rc_console 用
  * 增加了"死区 / 激活阈值 / 满量程"三个可配参数，和原实现一致
  * 急停保留锁存 + 防抖，语义不变
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

SWITCH_LOW = -1
SWITCH_MID = 0
SWITCH_HIGH = 1


@dataclass
class RemoteCommand:
    """摇杆一帧映射出来的机器人指令。"""

    active: bool = False           # 是否有有效摇杆输入（超过激活阈值）
    vx: float = 0.0                # 前后 m/s
    vy: float = 0.0                # 左右 m/s
    yaw: float = 0.0               # 转向 rad/s
    estop: bool = False            # CH7 高位（防抖后）
    estop_latched: bool = False    # 锁存状态
    raw: Dict[str, int] = field(default_factory=dict)   # 原始归一化值，页面显示用

    def to_dict(self) -> dict:
        return {
            "active": self.active,
            "vx": round(self.vx, 4),
            "vy": round(self.vy, 4),
            "yaw": round(self.yaw, 4),
            "estop": self.estop,
            "estop_latched": self.estop_latched,
            "raw": self.raw,
        }


class CommandMapper:
    """把 RemoteState.axes / switches 映射成 RemoteCommand。参数与仓库二同名。"""

    def __init__(
        self,
        max_vx: float = 0.8,
        max_vy: float = 0.3,
        max_yaw_rate: float = 0.5,
        invert_vx: bool = True,
        invert_vy: bool = False,
        invert_yaw: bool = True,
        active_threshold: int = 50,
        axis_full_scale: float = 660.0,
        estop_channel: int = 7,
        estop_level: str = "high",
        estop_debounce_frames: int = 3,
        estop_latch: bool = True,
    ) -> None:
        self.max_vx = float(max_vx)
        self.max_vy = float(max_vy)
        self.max_yaw = float(max_yaw_rate)
        self.invert_vx = bool(invert_vx)
        self.invert_vy = bool(invert_vy)
        self.invert_yaw = bool(invert_yaw)
        self.active_threshold = int(active_threshold)
        self.axis_full_scale = max(float(axis_full_scale), 1.0)
        self.estop_channel = int(estop_channel)
        self.estop_level = str(estop_level).strip().lower()
        self.estop_debounce_frames = max(int(estop_debounce_frames), 1)
        self.estop_latch = bool(estop_latch)

        self._estop_count = 0
        self._estop_latched = False
        self._estop_level_value = SWITCH_HIGH if self.estop_level == "high" else SWITCH_LOW

    # ------------------------------------------------------------------ 映射
    def map(self, axes: List[int], switches: List[int]) -> RemoteCommand:
        """axes: 10 个归一化值（顺序 CH1..CH10），switches: CH5..CH10 六态。"""
        cmd = RemoteCommand()

        ch1 = axes[0] if len(axes) > 0 else 0
        ch2 = axes[1] if len(axes) > 1 else 0
        ch3 = axes[2] if len(axes) > 2 else 0
        ch4 = axes[3] if len(axes) > 3 else 0

        cmd.raw = {
            "CH1": ch1, "CH2": ch2, "CH3": ch3, "CH4": ch4,
            "CH5": axes[4] if len(axes) > 4 else 0,
            "CH6": axes[5] if len(axes) > 5 else 0,
            "CH7": axes[6] if len(axes) > 6 else 0,
            "CH8": axes[7] if len(axes) > 7 else 0,
            "CH9": axes[8] if len(axes) > 8 else 0,
            "CH10": axes[9] if len(axes) > 9 else 0,
        }

        # 急停：CH7 打到指定电平，连续 N 帧才生效（防抖），生效后锁存
        level = self._switch_level(switches, self.estop_channel)
        if level == self._estop_level_value:
            self._estop_count += 1
        else:
            self._estop_count = 0
            if not self.estop_latch:
                self._estop_latched = False

        estop_now = self._estop_count >= self.estop_debounce_frames
        if estop_now and self.estop_latch:
            self._estop_latched = True
        cmd.estop = estop_now
        cmd.estop_latched = self._estop_latched

        if cmd.estop:
            # 急停帧不给速度
            return cmd

        active = any(abs(v) > self.active_threshold for v in (ch1, ch2, ch4))
        cmd.active = bool(active)
        if active:
            cmd.vx = self._axis_to_velocity(ch2, self.max_vx, self.invert_vx)
            cmd.vy = self._axis_to_velocity(ch4, self.max_vy, self.invert_vy)
            cmd.yaw = self._axis_to_velocity(ch1, self.max_yaw, self.invert_yaw)
        return cmd

    def reset_estop(self) -> None:
        self._estop_count = 0
        self._estop_latched = False

    # ------------------------------------------------------------------ 工具
    def _axis_to_velocity(self, raw_value: int, limit: float, invert: bool) -> float:
        if abs(raw_value) <= self.active_threshold:
            return 0.0
        scaled = max(-1.0, min(1.0, raw_value / self.axis_full_scale))
        if invert:
            scaled = -scaled
        return float(scaled * limit)

    @staticmethod
    def _switch_level(switches: List[int], channel: int) -> int:
        # switches[0] = CH5 ... switches[5] = CH10
        idx = channel - 5
        if 0 <= idx < len(switches):
            return switches[idx]
        return SWITCH_MID