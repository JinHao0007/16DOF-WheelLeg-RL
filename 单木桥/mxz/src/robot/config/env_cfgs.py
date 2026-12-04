"""单木桥（2027 RC 足式机器人挑战赛）训练环境配置。

任务：从一侧短边走上 3.0 m 长、0.40 m 宽、最高 100 mm 的单木桥，沿桥面正中
走到另一侧短边下去。桥宽固定（规则尺寸），只有桥高随课程从 20 mm 爬到 100 mm。

观测/动作不在这里定义：公共接口在文件末尾的 ``apply_unified_actions`` /
``apply_unified_obs`` 里一次性重建为 A-16-v1 动作（16 维）与 U-346-v1 观测
（actor 346 / critic 349），这里的 ``observations``、``actions`` 只是占位。

阶段（环境变量 ``BEAM_STAGE``，默认 ``full``）
    flat  纯平地，练站立/直行（桥高 0）
    low   桥高 20~48 mm，练上下桥
    mid   桥高 44~76 mm
    full  桥高 68~100 mm
    final 桥高 92~100 mm，固定满难度并关课程
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr as envs_dr
from mjlab.envs.mdp import joint_torques_l2, action_rate_l2, joint_pos_limits
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.viewer import ViewerConfig

from .. import naming
from ..naming import (
    BEAM_DX_END,
    BEAM_DX_START,
    BEAM_HALF_WIDTH,
    BEAM_LENGTH,
    BEAM_SPAWN_X,
    BEAM_WIDTH,
    STAND_BASE_HEIGHT,
)
from ..robot_cfg import get_robot_cfg
from ..mdp.lowpass_actions import (
    JointPositionDelayedLowPassActionCfg,
    JointVelocityDelayedLowPassActionCfg,
)
from ..mdp.rewards import joint_deviation_l2, track_linear_velocity_x, track_angular_velocity_z
from ..mdp.commands import UniformThresholdVelocityCommandCfg
from ..mdp import beam as beam_mdp
from ..terrains.beam import RCSingleBeamTerrainCfg
from wheelleg_unified import apply_unified_actions, apply_unified_obs

TASK_ID = "Robot-SingleBeam-RC-v0"

# ---------------------------------------------------------------- 场地尺寸
BEAM_TERRAIN_SIZE = (8.0, 1.6)   # patch：长 8 m（x）、宽 1.6 m（y）
BEAM_EPISODE_S = 20.0
BEAM_NUM_LEVELS = 10             # 桥高课程 10 档：20/29/37/46/55/64/73/81/90/100 mm
BEAM_HEIGHT_MAX = 0.10
BEAM_SPAWN_Y_JITTER = 0.0        # 地形 origin 不加横向偏差（改由 reset 事件加）

STAGE_FLAT = "flat"
STAGE_LOW = "low"
STAGE_MID = "mid"
STAGE_FULL = "full"
STAGE_FINAL = "final"
# 各阶段的桥体「绝对尺寸区间」，直接控制难度，而不是靠全局 difficulty 映射。
# 本机轮距 0.4122 m > 规则桥宽 0.40 m：四个轮子不可能同时踩上 0.40 m 桥面，
# 所以低阶段先用 0.62~0.52 m 的宽桥把「上桥 + 走完」学会，再逐阶段收敛到 0.40。
# 阶段内仍然跑地形课程（difficulty 0→1），高度/宽度都随 difficulty 线性插值。
_STAGE_BEAM = {
    STAGE_FLAT: {"height": (0.0, 0.0), "width": None},
    STAGE_LOW: {"height": (0.005, 0.030), "width": (0.62, 0.52)},
    STAGE_MID: {"height": (0.025, 0.060), "width": (0.52, 0.44)},
    STAGE_FULL: {"height": (0.050, 0.100), "width": (0.44, 0.40)},
    STAGE_FINAL: {"height": (0.090, 0.100), "width": None},
}
# 课程把 difficulty 0→1 摊到 10 行地形上：flat/final/play 用固定值，其余阶段铺满。
_STAGE_DIFFICULTY = {
    STAGE_FLAT: (0.0, 0.0),
    STAGE_LOW: (0.35, 0.35),
    STAGE_MID: (0.70, 0.70),
    STAGE_FULL: (0.90, 0.90),
    STAGE_FINAL: (1.0, 1.0),
}
WHEEL_GEOM_PATTERNS = (".*_wheel_Link_collision",)


def _stage() -> str:
    stage = os.environ.get("BEAM_STAGE", STAGE_FULL).strip().lower() or STAGE_FULL
    if stage not in _STAGE_BEAM:
        raise ValueError(f"BEAM_STAGE={stage!r} 无效，可选 {sorted(_STAGE_BEAM)}")
    return stage


def _simulation_cfg():
    from mjlab.sim import MujocoCfg, SimulationCfg

    return SimulationCfg(
        contact_sensor_maxmatch=128,
        nconmax=128,
        njmax=256,
        mujoco=MujocoCfg(timestep=0.005, iterations=150, impratio=100, cone="elliptic", ccd_iterations=16),
    )


def _make_sensors():
    feet_ground = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="body", pattern=naming.WHEEL_BODY_PATTERNS, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        # pos 用来区分「踩在桥面」（接触点高度≈桥高）和「落在地面」（≈0）。
        fields=("found", "force", "pos"),
        reduce="none",
        num_slots=1,
        history_length=3,
        track_air_time=True,
    )
    base_ground = ContactSensorCfg(
        name="base_ground_contact",
        primary=ContactMatch(mode="body", pattern=naming.BASE_BODY, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    body_collision = ContactSensorCfg(
        name="body_collision",
        primary=ContactMatch(mode="body", pattern=naming.BODY_COLLISION_PATTERNS, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    return feet_ground, base_ground, body_collision


def _make_base_env_cfg() -> ManagerBasedRlEnvCfg:
    feet_ground_cfg, base_ground_cfg, body_collision_cfg = _make_sensors()

    actor_terms = {
        "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel),
        "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
        "command": ObservationTermCfg(func=envs_mdp.generated_commands, params={"command_name": "twist"}),
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=naming.LEG_JOINT_PATTERNS)},
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=naming.LEG_JOINT_PATTERNS)},
        ),
        "wheel_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=naming.WHEEL_JOINT_PATTERNS)},
        ),
        "actions": ObservationTermCfg(func=velocity_mdp.last_action),
    }
    observations = {
        "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True, enable_corruption=False),
        "critic": ObservationGroupCfg(terms=dict(actor_terms), concatenate_terms=True, enable_corruption=False),
    }

    actions = {
        "leg_joint_pos": JointPositionDelayedLowPassActionCfg(
            entity_name="robot",
            actuator_names=naming.LEG_JOINT_PATTERNS,
            scale={".*_hip_joint": 0.125, "^(?!.*_hip_joint).*": 0.25},
            use_default_offset=True,
            control_frequency=50.0,
            cut_off_frequency=5.0,
            min_delay=0,
            max_delay=2,
        ),
        "wheel_joint_vel": JointVelocityDelayedLowPassActionCfg(
            entity_name="robot",
            actuator_names=naming.WHEEL_JOINT_PATTERNS,
            scale=naming.WHEEL_VEL_SCALE,
            offset=0.0,
            use_default_offset=False,
            control_frequency=50.0,
            cut_off_frequency=15.0,
            min_delay=0,
            max_delay=2,
        ),
    }

    commands = {
        "twist": UniformThresholdVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(8.0, 8.0),
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            heading_command=False,
            rel_forward_envs=1.0,
            rel_lateral_envs=0.0,
            rel_yaw_envs=0.0,
            ranges=UniformThresholdVelocityCommandCfg.Ranges(
                lin_vel_x=(0.35, 0.70),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(0.0, 0.0),
                heading=None,
            ),
        )
    }

    events = {
        "reset_scene": EventTermCfg(func=envs_mdp.reset_scene_to_default, mode="reset"),
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.02, 0.02), "y": (-0.05, 0.05), "z": (0.0, 0.0), "yaw": (-0.03, 0.03)},
                "velocity_range": {"x": (-0.05, 0.05), "y": (0.0, 0.0), "z": (0.0, 0.0)},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        ),
        "push_robot": EventTermCfg(
            func=envs_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(8.0, 12.0),
            params={"velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}, "asset_cfg": SceneEntityCfg("robot")},
        ),
        # 桥面为绿色水性漆 + 橡胶轮，摩擦系数按实测区间做 startup 随机化。
        "wheel_friction": EventTermCfg(
            func=envs_dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOM_PATTERNS),
                "operation": "abs",
                "ranges": (0.50, 0.80),
            },
        ),
    }

    # 占位奖励（beam_env_cfg 整组替换）。
    rewards = {
        "track_lin_vel_x": RewardTermCfg(
            func=track_linear_velocity_x, weight=0.6, params={"std": 0.25, "command_name": "twist"}
        ),
        "track_ang_vel_z": RewardTermCfg(
            func=track_angular_velocity_z, weight=0.2, params={"std": 0.4, "command_name": "twist"}
        ),
        "upright": RewardTermCfg(
            func=velocity_mdp.upright, weight=1.0,
            params={"std": 0.5, "asset_cfg": SceneEntityCfg("robot", body_names=(naming.BASE_BODY,))},
        ),
        "joint_torques": RewardTermCfg(func=joint_torques_l2, weight=-2.0e-5),
        "joint_acc": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-2.5e-7),
        "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.02),
        "joint_pos_limits": RewardTermCfg(func=joint_pos_limits, weight=-5.0),
        "is_terminated": RewardTermCfg(func=envs_mdp.is_terminated, weight=-8.0),
    }

    terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "bad_orientation": TerminationTermCfg(func=envs_mdp.bad_orientation, params={"limit_angle": 0.6}),
        "base_ground_contact": TerminationTermCfg(
            func=velocity_mdp.illegal_contact, params={"sensor_name": "base_ground_contact"},
        ),
        "nan_detection": TerminationTermCfg(func=envs_mdp.nan_detection),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=2048,
            env_spacing=2.5,
            terrain=TerrainEntityCfg(
                terrain_type="generator",
                terrain_generator=TerrainGeneratorCfg(
                    size=BEAM_TERRAIN_SIZE,
                    border_width=2.0,
                    num_rows=BEAM_NUM_LEVELS,
                    num_cols=1,
                    sub_terrains={
                        "single_beam": RCSingleBeamTerrainCfg(size=BEAM_TERRAIN_SIZE, proportion=1.0),
                    },
                ),
            ),
            sensors=(feet_ground_cfg, base_ground_cfg, body_collision_cfg),
        ),
        commands=commands,
        actions=actions,
        observations=observations,
        rewards=rewards,
        terminations=terminations,
        events=events,
        metrics={},
        curriculum={},
        decimation=4,
        episode_length_s=BEAM_EPISODE_S,
        sim=_simulation_cfg(),
        viewer=ViewerConfig(body_name=naming.BASE_BODY, distance=3.0, elevation=-20.0, azimuth=45.0),
    )
    cfg.only_positive_rewards = False
    return cfg


def beam_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """单木桥任务配置。``play=True`` 用于 viser / mjlab scene 回放。"""
    stage = _stage()
    cfg = _make_base_env_cfg()

    # ------------------------------------------------------------- 地形
    # 回放只看比赛设置：固定满难度 10 cm 桥，不跑课程。
    difficulty = (1.0, 1.0) if play else _STAGE_DIFFICULTY[stage]
    beam = _STAGE_BEAM[stage]
    num_rows = 1
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=BEAM_TERRAIN_SIZE,
            border_width=2.0,
            num_rows=num_rows,
            num_cols=1,
            curriculum=False,
            difficulty_range=difficulty,
            sub_terrains={
                "single_beam": RCSingleBeamTerrainCfg(
                    proportion=1.0,
                    size=BEAM_TERRAIN_SIZE,
                    beam_length=BEAM_LENGTH,
                    beam_width=BEAM_WIDTH,
                    beam_width_range=beam["width"],
                    beam_height_range=beam["height"],
                    beam_start_x=BEAM_DX_START + BEAM_SPAWN_X,
                    spawn_x=BEAM_SPAWN_X,
                    spawn_y_jitter=0.0 if play else BEAM_SPAWN_Y_JITTER,
                ),
            },
        ),
    )
    cfg.scene.terrain.num_envs = 1 if play else 2048
    cfg.scene.terrain.env_spacing = 2.5

    # ------------------------------------------------------------- 指令
    twist = cfg.commands["twist"]
    if stage == STAGE_FLAT:
        twist.ranges.lin_vel_x = (0.40, 0.90)
    elif stage == STAGE_FINAL:
        twist.ranges.lin_vel_x = (0.35, 0.72)
    if play:
        twist.ranges.lin_vel_x = (0.20, 0.80)

    # ------------------------------------------------------------- 奖励
    cfg.rewards = {
        # 1) 沿桥推进：主信号，封顶在下桥后 0.35 m，绕路/后退不加分
        "forward_progress": RewardTermCfg(
            func=beam_mdp.beam_forward_progress, weight=1.8,
            params={"start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END, "margin": 0.35},
        ),
        "track_lin_vel_x": RewardTermCfg(
            func=track_linear_velocity_x, weight=0.6, params={"std": 0.25, "command_name": "twist"},
        ),
        # 2) 中线精度：|dy| 越小越接近 1（0.055 m 尺度的高斯）
        "center_accuracy": RewardTermCfg(
            func=beam_mdp.beam_center_accuracy, weight=2.0,
            params={"half_width": BEAM_HALF_WIDTH, "sigma": 0.055,
                    "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        # 3) 四轮踩在桥面内：本机轮距 0.4122 m 略宽于 0.40 m 桥，但胎面内侧只压住约 21 mm，
        "wheel_support": RewardTermCfg(
            func=beam_mdp.beam_wheel_support, weight=1.5,
            params={"sensor_name": "feet_ground_contact", "half_width": BEAM_HALF_WIDTH,
                    "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        # 4) 航向贴合桥轴
        "yaw_align": RewardTermCfg(
            func=beam_mdp.beam_yaw_align, weight=0.4,
            params={"sigma": 0.25, "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        # 5) 离桥沿太近提前疼
        "edge_penalty": RewardTermCfg(
            func=beam_mdp.beam_edge_penalty, weight=-4.0,
            params={"half_width": BEAM_HALF_WIDTH, "safe_margin": 0.05,
                    "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        # 6) 机身高度跟随桥面 + 水平度 + 别打滑
        "base_height": RewardTermCfg(
            func=beam_mdp.beam_base_height_band, weight=-1.0,
            params={"height": BEAM_HEIGHT_MAX, "start_dx": BEAM_DX_START,
                    "end_dx": BEAM_DX_END, "gain": 40.0},
        ),
        "flat_orientation": RewardTermCfg(func=beam_mdp.beam_flat_orientation, weight=-1.5),
        "wheel_slip": RewardTermCfg(
            func=beam_mdp.beam_wheel_slip, weight=-0.30,
            params={"sensor_name": "feet_ground_contact"},
        ),
        # 7) 别磨蹭、别冲太快
        "idle": RewardTermCfg(
            func=beam_mdp.beam_idle, weight=-0.5,
            params={"start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END, "min_speed": 0.10},
        ),
        "overspeed": RewardTermCfg(func=beam_mdp.beam_overspeed, weight=-0.5, params={"max_speed": 0.90}),
        # 8) 常规正则
        "joint_torques": RewardTermCfg(func=joint_torques_l2, weight=-2.0e-5),
        "joint_acc": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-2.5e-7),
        "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.02),
        "joint_pos_limits": RewardTermCfg(func=joint_pos_limits, weight=-5.0),
        "joint_deviation": RewardTermCfg(
            func=joint_deviation_l2, weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=naming.LEG_JOINT_PATTERNS),
                    "relax_range": (1.9, 3.3), "relax_scale": 0.10},
        ),
        "body_collision": RewardTermCfg(
            func=velocity_mdp.self_collision_cost, weight=-0.5, params={"sensor_name": "body_collision"},
        ),
        # 9) 结果信号
        "goal_reached": RewardTermCfg(
            func=beam_mdp.beam_goal_bonus, weight=60.0,
            params={"start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        "is_terminated": RewardTermCfg(func=envs_mdp.is_terminated, weight=-8.0),
        "time_out": RewardTermCfg(func=beam_mdp.beam_time_out, weight=-8.0),
    }

    # ------------------------------------------------------------- 终止
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "bad_orientation": TerminationTermCfg(func=beam_mdp.beam_bad_orientation, params={"limit": 0.6}),
        # 规则「从侧面摔下」：机身中心横向越出桥宽
        "fell_off_side": TerminationTermCfg(
            func=beam_mdp.beam_fell_off_side,
            params={"half_width": BEAM_HALF_WIDTH, "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        # 规则「1/2 以上足着地（含 1/2）」：桥段区域内落地轮 >= 2
        "half_feet_on_floor": TerminationTermCfg(
            func=beam_mdp.beam_half_feet_on_floor,
            params={"sensor_name": "feet_ground_contact", "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        "fell_low": TerminationTermCfg(
            func=beam_mdp.beam_fell_low,
            params={"min_height": STAND_BASE_HEIGHT - 0.10, "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        # 成功：越过出口面且横向仍在桥宽内
        "goal_reached": TerminationTermCfg(
            func=beam_mdp.beam_goal, params={"start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
        "base_ground_contact": TerminationTermCfg(
            func=velocity_mdp.illegal_contact, params={"sensor_name": "base_ground_contact"},
        ),
        "nan_detection": TerminationTermCfg(func=envs_mdp.nan_detection),
    }

    # ------------------------------------------------------------- 指标
    # flat 阶段没有桥（桥高 0，纯平地行走），规则类终止必须关掉：
    # 否则机器人走到 x = BEAM_DX_START 就会被「落地轮 >= 2」误判成违规。
    if stage == STAGE_FLAT:
        cfg.terminations.pop("half_feet_on_floor", None)
        cfg.terminations.pop("fell_off_side", None)
        cfg.terminations.pop("fell_low", None)
        # 平地阶段桥段区间（dx > 1.3）在 20 s 内基本走不到，若中线/航向奖励只在
        # 桥段生效，策略会收敛到「原地站住」的局部最优（首轮 1000 迭代实测：
        # progress ~0、error_vel_xy 0.46 m/s、error_vel_yaw 1.12 rad/s）。
        # 因此这三项在 flat 阶段改为全程生效，并加大前进/航向权重。
        cfg.rewards["center_accuracy"].params["on_span_only"] = False
        cfg.rewards["yaw_align"].params["on_span_only"] = False
        cfg.rewards["yaw_align"].weight = 0.8
        cfg.rewards["track_lin_vel_x"].weight = 1.2
        cfg.rewards["wheel_slip"].weight = -0.15

    if stage in (STAGE_LOW, STAGE_MID, STAGE_FULL, STAGE_FINAL):
        # 桥阶段：结构奖励（中线/航向/支撑）都是按步累加的，站着不动就能吃满。
        # 实测 low 首轮 1000 迭代收敛到「停在桥上」：progress 0.11、crossed 0、
        # error_vel_xy 1.39 m/s、time_out 2.6 次/回合、mean_episode_length 1000。
        # 对策：① 磨蹭直接判输；② 压低按步项、抬高前进项与超时惩罚。
        cfg.terminations["stalled"] = TerminationTermCfg(
            func=beam_mdp.beam_stalled,
            params={"min_dx": 0.45, "grace_s": 6.0, "stall_s": 5.0,
                    "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        )
        cfg.rewards["forward_progress"].weight = 3.0
        cfg.rewards["center_accuracy"].weight = 1.0
        cfg.rewards["wheel_support"].weight = 0.8
        cfg.rewards["yaw_align"].weight = 0.3
        cfg.rewards["idle"].weight = -1.5
        cfg.rewards["time_out"].weight = -12.0

    cfg.metrics = {
        # reduce="last"：过桥/进度是「到 episode 结束时的状态」，按步平均会把
        # 一次性事件摊成 1/步数（实测 crossed 恒等于 1/458=0.0022），
        # 看起来像「从没过桥」，其实每周目都过。
        "progress": MetricsTermCfg(
            func=beam_mdp.beam_progress_metric,
            params={"start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
            reduce="last",
        ),
        "crossed": MetricsTermCfg(
            func=beam_mdp.beam_crossed_metric,
            params={"start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
            reduce="last",
        ),
        "wheel_support": MetricsTermCfg(
            func=beam_mdp.beam_support_metric,
            params={"sensor_name": "feet_ground_contact", "half_width": BEAM_HALF_WIDTH,
                    "start_dx": BEAM_DX_START, "end_dx": BEAM_DX_END},
        ),
    }

    # ------------------------------------------------------------- 课程
    # 阶段内不再跑地形等级课程：等级提升时会改写 env_origins 而不传送机器人，
    # x_rel 会突然跳变，既会让 just_crossed 误触发（实测 goal_reached 4.79/ep
    # 而 crossed 只有 0.0023），也会让等级索引越界触发 CUDA device assert。
    # 阶梯改由 5 个阶段本身承担，每阶段一个固定难度。
    cfg.curriculum = {}

    # ------------------------------------------------------------- 回放
    if play:
        cfg.episode_length_s = 1.0e9
        cfg.scene.num_envs = 1
        cfg.events.pop("push_robot", None)

    # 公共接口最后重建动作与观测（顺序不能变）。
    # unified_training 决定 UnifiedPerception 是否施加 10 Hz 采样 / ±3 cm 噪声，
    # 必须在 apply_unified_* 之前设好；回放时关掉。
    cfg.unified_training = not play
    apply_unified_actions(cfg)
    apply_unified_obs(cfg)
    return cfg