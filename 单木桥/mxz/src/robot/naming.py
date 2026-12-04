"""机器人与场地命名常量。

本项目用公共接口的 MXZ 机型（25.1 kg），因此命名常量一律转发
``wheelleg_unified.mxz.naming``，保证训练实体、观测、奖励、脚本读的是同一份定义；
本项目只额外增加「单木桥」相关的场地常量。
"""

from __future__ import annotations

from wheelleg_unified.mxz.naming import (  # noqa: F401
    ALL_JOINT_NAMES,
    BASE_BODY,
    BODY_COLLISION_PATTERNS,
    CALF_JOINT_PATTERNS,
    DAMPING_CALF,
    DAMPING_LEG,
    DAMPING_WHEEL,
    EFFORT_CALF,
    EFFORT_HIP,
    EFFORT_THIGH,
    EFFORT_WHEEL,
    FRONT_LEGS,
    HIP_JOINT_PATTERNS,
    LEG_JOINT_NAMES,
    LEG_JOINT_PATTERNS,
    LEG_ORDER,
    MIRROR_ABDUCTION_PAIRS,
    MIRROR_SAGITTAL_PAIRS,
    REAR_LEGS,
    SAGITTAL_JOINT_PATTERNS,
    STAND_BASE_HEIGHT,
    STAND_JOINT_POS,
    STAND_JOINT_POS_BY_NAME,
    STAND_TARGET_HEIGHT,
    STIFFNESS_CALF,
    STIFFNESS_LEG,
    THIGH_JOINT_PATTERNS,
    WHEEL_BASE,
    WHEEL_BODY_PATTERNS,
    WHEEL_JOINT_NAMES,
    WHEEL_JOINT_PATTERNS,
    WHEEL_RADIUS,
    WHEEL_SIDE_SIGNS,
    WHEEL_TRACK,
)

# 动作缩放（与 A-16-v1 契约一致：腿 0.25 rad、轮 10 rad/s）。
LEG_POS_SCALE = 0.25
WHEEL_VEL_SCALE = 10.0

# --------------------------------------------------------------------------- #
# 单木桥场地常量（patch 局部坐标，x 正向为前进方向，原点=出生点在地面上的投影）
# --------------------------------------------------------------------------- #
BEAM_LENGTH = 3.0            # 规则：桥长 3000 mm
BEAM_WIDTH = 0.40            # 规则：桥宽 400 mm
BEAM_HALF_WIDTH = 0.5 * BEAM_WIDTH
BEAM_START_X = 2.0           # 桥起点（patch 内 x）
BEAM_SPAWN_X = 0.6           # 出生点（patch 内 x）
BEAM_DX_START = BEAM_START_X - BEAM_SPAWN_X                    # 1.4 m：入口面
BEAM_DX_END = BEAM_START_X + BEAM_LENGTH - BEAM_SPAWN_X        # 4.4 m：出口面
BEAM_GOAL_DX = BEAM_DX_END + 1.9                               # 6.3 m：胜利点