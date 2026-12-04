"""单木桥障碍的奖励、终止、指标与课程。

坐标约定
--------
所有量都在「patch 局部坐标」下计算：x = 沿桥前进方向，y = 横向，
原点 = 出生点在地面上的投影（即 ``env.scene.env_origins``）。
``dx`` 表示相对出生点的前进距离，桥的入口面在 ``start_dx``，出口面在 ``end_dx``。

判定口径（对齐 robocon_2027_rules_v2.0 单木桥条文）
--------------------------------------------------
* 从一侧短边进、另一侧短边出：以机身中心越过出口面且横向仍在桥宽内为通过；
* 从侧面掉下：机身中心横向越出桥宽（桥面宽 0.40 m，中心容差 ±0.20 m）；
* 「1/2 以上足着地」：6 cm 以上的桥身不可能让轮子既踩桥面又踩地面，
  因此只要在桥段区域内悬空轮数 >= 2（即落地轮 >= 2）就判违规。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg

from ..naming import BASE_BODY, LEG_ORDER, STAND_BASE_HEIGHT, WHEEL_RADIUS

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


@dataclass
class _BeamTrack:
    """单个 episode 内的桥面状态（按 env 并行的张量）。"""

    start_dx: torch.Tensor
    end_dx: torch.Tensor
    x: torch.Tensor
    dy: torch.Tensor
    heading: torch.Tensor
    on_span: torch.Tensor
    on_deck: torch.Tensor
    crossed: torch.Tensor
    ever_crossed: torch.Tensor
    ever_fell: torch.Tensor
    mark_x: torch.Tensor  # 最近一次「有效前进」的位置
    mark_t: torch.Tensor  # 最近一次「有效前进」的时刻（秒）


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _root_xy_rel(env, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG):
    asset = env.scene[asset_cfg.name]
    pos = asset.data.root_link_pos_w[:, :3] - env.scene.env_origins[:, :3]
    return pos[:, 0], pos[:, 1], pos[:, 2], asset


def _heading(asset) -> torch.Tensor:
    heading = getattr(asset.data, "heading_w", None)
    if heading is None:  # 兜底：从四元数取 yaw
        from mjlab.utils.lab_api.math import quat_to_euler_xyz  # pragma: no cover

        quat = asset.data.root_link_pose_w[:, 3:7]
        return quat_to_euler_xyz(quat)[:, 2]
    return heading


def _wheel_state(env, sensor_name: str, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG):
    """返回 (接触掩码 [B, 4], 轮心高度 [B, 4], 轮心横向 [B, 4], 触地点高度 [B, 4])。

    全部相对 env origin，不含世界坐标偏置。
    """
    asset = env.scene[asset_cfg.name]
    ids = getattr(env, "_beam_wheel_ids", None)
    if ids is None:
        ids = asset.find_bodies(tuple(f"{leg}_wheel_Link" for leg in LEG_ORDER), preserve_order=True)[0]
        env._beam_wheel_ids = ids
    pos_w = getattr(asset.data, "body_link_pos_w", None)
    if pos_w is None:  # pragma: no cover - 兼容旧版 mjlab
        pos_w = asset.data.body_pos_w
    local = pos_w[:, ids, :] - env.scene.env_origins[:, None, :]
    sensor = env.scene[sensor_name]
    found = sensor.data.found
    if found.ndim == 3:  # [B, slots, bodies] -> 合并 slot
        found = found.any(dim=1)
    contact = found > 0.5
    contact_z = None
    cpos = getattr(sensor.data, "pos", None)
    if cpos is not None:
        z = cpos[..., 2] - env.scene.env_origins[:, None, 2] if cpos.ndim == 3 else None
        if z is not None and z.shape[1] == local.shape[1]:
            contact_z = z
    return contact, local[:, :, 2], local[:, :, 1], contact_z


def _track(
    env,
    start_dx: float,
    end_dx: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> _BeamTrack:
    """每步只算一次并缓存，供奖励/终止/指标共用。"""
    cached = getattr(env, "_beam_track_cache", None)
    if cached is not None and cached[0] == env.common_step_counter:
        return cached[1]

    x, dy, _z, asset = _root_xy_rel(env, asset_cfg)
    heading = _heading(asset)
    state = getattr(env, "_beam_track", None)
    if state is None:
        zeros_b = torch.zeros_like(x, dtype=torch.bool)
        state = _BeamTrack(
            start_dx=torch.full_like(x, float(start_dx)),
            end_dx=torch.full_like(x, float(end_dx)),
            x=x,
            dy=dy,
            heading=heading,
            on_span=zeros_b,
            on_deck=zeros_b,
            crossed=zeros_b,
            ever_crossed=zeros_b.clone(),
            ever_fell=zeros_b.clone(),
            mark_x=x.clone(),
            mark_t=torch.zeros_like(x),
        )
        env._beam_track = state

    buf = env.episode_length_buf
    last_buf = getattr(env, "_beam_last_buf", None)
    reset = torch.zeros_like(buf, dtype=torch.bool)
    if last_buf is not None:
        reset = (buf <= 1) | (buf < last_buf)
    else:
        reset = buf <= 1
    if bool(reset.any()):
        state.ever_crossed = torch.where(reset, torch.zeros_like(state.ever_crossed), state.ever_crossed)
        state.ever_fell = torch.where(reset, torch.zeros_like(state.ever_fell), state.ever_fell)
        state.crossed = torch.where(reset, torch.zeros_like(state.crossed), state.crossed)

    state.start_dx = torch.full_like(x, float(start_dx))
    state.end_dx = torch.full_like(x, float(end_dx))
    state.x = x
    state.dy = dy
    state.heading = heading
    state.on_span = (x > start_dx - 0.10) & (x < end_dx + 0.60)
    # 「应该整机在桥上」的判定窗口：机身中心比桥头再多走 0.55 m（约 1.2 个轴距），
    # 此时四个轮子都已在桥面区域内，落地才算真违规——避免上桥瞬间误判。
    state.on_deck = (x > start_dx + 0.55) & (x < end_dx + 0.15)

    # 「有效前进」水印：每前进 0.10 m 刷新一次时刻，供 beam_stalled 识别原地磨蹭。
    t_now = buf.to(x.dtype) * float(env.step_dt)
    state.mark_x = torch.where(reset, x, state.mark_x)
    state.mark_t = torch.where(reset, torch.zeros_like(t_now), state.mark_t)
    moved = x > state.mark_x + 0.10
    state.mark_x = torch.where(moved, x, state.mark_x)
    state.mark_t = torch.where(moved, t_now, state.mark_t)
    state.mark_t = state.mark_t.clamp(max=t_now)

    just_crossed = (~state.crossed) & (x > end_dx + 0.15) & (dy.abs() <= 0.24)
    state.crossed = state.crossed | just_crossed
    state.ever_crossed = state.ever_crossed | just_crossed

    env._beam_last_buf = buf.clone()
    env._beam_track_cache = (env.common_step_counter, state)
    return state


def _log(env, key: str, value: float) -> None:
    try:
        env.log(key, value)
    except Exception:  # pragma: no cover
        pass


# --------------------------------------------------------------------------- #
# 奖励项
# --------------------------------------------------------------------------- #
def beam_forward_progress(
    env,
    end_dx: float,
    start_dx: float,
    margin: float = 0.35,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """沿桥方向的推进量（按步差分，封顶在下桥后 margin 米处防止刷分）。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    cap = end_dx + margin
    clamped = track.x.clamp(min=-1.0, max=cap)
    last = getattr(env, "_beam_last_x", None)
    if last is None:
        last = torch.full_like(clamped, float("-inf"))
    delta = clamped - last
    delta = torch.where(torch.isnan(delta), torch.zeros_like(delta), delta)
    delta = delta.clamp(min=-0.1, max=0.1)
    env._beam_last_x = clamped
    buf = env.episode_length_buf
    last_buf = getattr(env, "_beam_progress_buf", None)
    if last_buf is not None:
        reset = (buf <= 1) | (buf < last_buf)
        delta = torch.where(reset, torch.zeros_like(delta), delta)
    env._beam_progress_buf = buf.clone()
    return delta


def beam_center_accuracy(
    env,
    half_width: float,
    sigma: float = 0.055,
    start_dx: float = 1.0,
    end_dx: float = 5.0,
    on_span_only: bool = True,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """桥段区域内中线精度：|dy| 越小越接近 1（高斯型，非严格阈值）。

    ``on_span_only=False`` 时全程生效（平地阶段用：没有桥，但走直线仍然要奖励，
    否则策略会停在出生点不动 —— 首轮 1000 迭代的实测结果）。
    """
    track = _track(env, start_dx, end_dx, asset_cfg)
    value = torch.exp(-torch.square(track.dy / sigma))
    return value * track.on_span.float() if on_span_only else value


def beam_wheel_support(
    env,
    sensor_name: str = "feet_ground_contact",
    half_width: float = 0.20,
    inset: float = 0.012,
    start_dx: float = 1.0,
    end_dx: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """每根轮子「踩在桥面内」的比例（本机轮距 0.4122 m 略宽于 0.40 m 桥，
    但轮胎宽 54 mm，胎面内侧仍压住桥面约 21 mm —— 横向容差只有 ±2 cm，
    所以这个项就是让策略把四轮都稳稳压在桥面上的主要驱动力）。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    contact, _z, wheel_y, _cz = _wheel_state(env, sensor_name, asset_cfg)
    inside = wheel_y.abs() <= (half_width - inset)
    supported = (contact & inside).float().sum(dim=1) / float(len(LEG_ORDER))
    return supported * track.on_span.float()


def beam_yaw_align(
    env,
    sigma: float = 0.25,
    start_dx: float = 1.0,
    end_dx: float = 5.0,
    on_span_only: bool = True,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """航向贴合桥轴（heading 归一到 ±π 后取高斯）。

    ``on_span_only=False`` 时全程生效（平地阶段必须全程按住航向：命令里的
    ang_vel_z 恒为 0，若航向奖励只在桥段生效，策略在平地上会自由打转）。
    """
    track = _track(env, start_dx, end_dx, asset_cfg)
    err = torch.atan2(torch.sin(track.heading), torch.cos(track.heading))
    value = torch.exp(-torch.square(err / sigma))
    return value * track.on_span.float() if on_span_only else value


def beam_edge_penalty(
    env,
    half_width: float = 0.20,
    safe_margin: float = 0.05,
    start_dx: float = 1.0,
    end_dx: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """离桥沿太近就开始疼，比直接判定掉落更早给出梯度。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    excess = (track.dy.abs() - (half_width - safe_margin)).clamp(min=0.0)
    return excess * track.on_span.float()


def beam_base_height_band(
    env,
    height: float = 0.10,
    start_dx: float = 1.4,
    end_dx: float = 4.4,
    gain: float = 40.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """机身高度跟随桥面，用二次误差保持机身在工作空间内。

    实测（tools/check_stand_on_beam.py，零动作参考站姿站在桥面正中）：
        桥高 0.02 m -> base_z 0.327   （桥面以上 0.307）
        桥高 0.06 m -> base_z 0.369   （桥面以上 0.309）
        桥高 0.10 m -> base_z 0.381   （桥面以上 0.281）
    桥沿像楔子把两条腿往里挤，机身比平地站姿（0.328）矮 2~5 cm，
    所以目标取 ``STAND_BASE_HEIGHT + 0.45 * 桥高`` 才能贴合真实站姿。
    """
    track = _track(env, start_dx, end_dx, asset_cfg)
    _x, _dy, z, _asset = _root_xy_rel(env, asset_cfg)
    ramp = ((track.x - (start_dx - 0.30)) / (end_dx - start_dx + 0.30)).clamp(0.0, 1.0)
    target = STAND_BASE_HEIGHT + 0.45 * height * ramp
    return -gain * torch.square(z - target)


def beam_wheel_slip(
    env,
    sensor_name: str = "feet_ground_contact",
    wheel_radius: float = WHEEL_RADIUS,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """轮子打滑：轮缘线速度与机身前进速度之差（只算接触中的轮子）。"""
    asset = env.scene[asset_cfg.name]
    _x, _dy, _z, _ = _root_xy_rel(env, asset_cfg)
    vel = asset.data.joint_vel
    ids = getattr(env, "_beam_wheel_joint_ids", None)
    if ids is None:
        ids = asset.find_joints([f"{leg}_wheel_joint" for leg in LEG_ORDER], preserve_order=True)[0]
        env._beam_wheel_joint_ids = ids
    wheel_speed = vel[:, ids] * wheel_radius
    contact, _z, _wy = _wheel_state(env, sensor_name, asset_cfg)[:3]
    forward = asset.data.root_link_lin_vel_b[:, 0:1]
    diff = (wheel_speed - forward).abs() * contact.float()
    return diff.mean(dim=1) / 4.0


def beam_idle(
    env,
    start_dx: float = 1.0,
    end_dx: float = 5.0,
    min_speed: float = 0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """桥前磨蹭惩罚：在桥段区间内速度过低或原地打转。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    asset = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    slow = (speed < min_speed).float()
    return slow * track.on_span.float()


def beam_overspeed(
    env,
    max_speed: float = 0.90,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """速度上限：桥上冲太快必然摔，给个软上限。"""
    asset = env.scene[asset_cfg.name]
    speed = torch.linalg.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    return (speed - max_speed).clamp(min=0.0)


def beam_flat_orientation(
    env,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """机身水平度：gravity_b 的 xy 分量平方和（0=完全水平）。"""
    asset = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b
    return torch.square(gravity[:, 0]) + torch.square(gravity[:, 1])


def beam_goal_bonus(
    env,
    start_dx: float,
    end_dx: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """越过出口面（横向仍在桥宽内）给一次性大奖励。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    return track.crossed.float()


def beam_time_out(env) -> torch.Tensor:
    return envs_mdp.time_out(env).float()


def beam_is_terminated(env) -> torch.Tensor:
    return env.reset_terminated.float()


# --------------------------------------------------------------------------- #
# 终止项
# --------------------------------------------------------------------------- #
def beam_bad_orientation(env, limit: float = 0.6, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """横滚/俯仰超过 limit（rad）即判翻倒。"""
    asset = env.scene[asset_cfg.name]
    gravity = asset.data.projected_gravity_b
    tilt = torch.sqrt(torch.square(gravity[:, 0]) + torch.square(gravity[:, 1]))
    return tilt > float(torch.sin(torch.tensor(limit)) + 1e-6)


def beam_half_feet_on_floor(
    env,
    sensor_name: str = "feet_ground_contact",
    beam_top: float = 0.045,
    deck_tol: float = 0.003,
    start_dx: float = 1.4,
    end_dx: float = 4.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """规则「1/2 以上足着地须重过」：整机应在桥上时，落地轮 >= 2 即判违规。

    只在 on_deck（机身中心越过桥头 0.55 m）窗口内判定，避免上桥/下桥瞬间误判。

    判定方式改为**自标定**：桥面是水平面，同一时刻四轮里最高的接触点就是桥面
    高度（只要有一个轮子踩在桥上），比它低 ``deck_tol`` 以上的轮子就算踩在地面。
    早期版本把「接触点 z < 0.010 m」写死成地面，结果 5 mm 桥面上所有轮子
    （接触点 z = 0.005）都被误判成落地，low 阶段整段训练被这条终止吃掉。
    接触点不可用时退化为「轮心高度 < 轮半径 + 0.5*beam_top」。
    """
    track = _track(env, start_dx, end_dx, asset_cfg)
    contact, wheel_z, _wy, contact_z = _wheel_state(env, sensor_name, asset_cfg)
    if contact_z is not None:
        neg_inf = torch.full_like(contact_z, -1.0)
        deck_z = torch.where(contact, contact_z, neg_inf).max(dim=1).values
        on_floor = contact & (contact_z < (deck_z - deck_tol).unsqueeze(1))
    else:  # pragma: no cover - 无 pos 字段时的退化路径
        on_floor = contact & (wheel_z < WHEEL_RADIUS + 0.5 * beam_top)
    # 判定窗口比 on_deck 更窄：下桥时前轮先落到地面（桥是 5~10 cm 高的台子，
    # 下桥必然有 2 个轮子先着地），那一段不算「在桥上落地」。
    core = (track.x > start_dx + 0.55) & (track.x < end_dx - 0.40)
    return core & (on_floor.float().sum(dim=1) >= 2.0)


def beam_fell_off_side(
    env,
    half_width: float = 0.20,
    start_dx: float = 1.4,
    end_dx: float = 4.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """机身中心横向越出桥宽（从侧面掉下去）。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    fell = (track.dy.abs() > half_width) & (track.x < end_dx + 0.40)
    return track.on_span & fell


def beam_fell_low(
    env,
    min_height: float = 0.24,
    start_dx: float = 1.4,
    end_dx: float = 4.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """机身高度掉到桥面高度以下（掉下桥/跪到地上）。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    _x, _dy, z, _asset = _root_xy_rel(env, asset_cfg)
    return track.on_deck & (z < min_height)


def beam_goal(
    env,
    start_dx: float,
    end_dx: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """成功通过：机身中心越过出口面且横向仍在桥宽内。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    return track.crossed


def beam_stalled(
    env,
    min_dx: float = 0.45,
    grace_s: float = 6.0,
    stall_s: float = 5.0,
    start_dx: float = 1.4,
    end_dx: float = 4.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """磨蹭终止：长时间不往前走就判输（治「站桩吃结构奖励」的局部最优）。

    两种情形都算磨蹭，且都已过桥的不再判：
    1. 开局 ``grace_s`` 秒后仍没走到 ``min_dx``（连桥头都没到）；
    2. 连续 ``stall_s`` 秒没有有效前进（每 0.10 m 才刷新一次水印）。

    为什么需要它：桥前/桥上的中线、航向、支撑奖励都是「按步累加」的，
    站着不动就能把这几项吃满；只靠增加前进奖励的权重压不住，
    直接把这个动作判成失败最干净（对应 HighWall 的 idle 教训）。
    """
    track = _track(env, start_dx, end_dx, asset_cfg)
    t = track.mark_t.new_tensor(0.0) + env.episode_length_buf.to(track.x.dtype) * float(env.step_dt)
    too_slow_start = (t > grace_s) & (track.x < min_dx)
    frozen = (t - track.mark_t) > stall_s
    return (~track.ever_crossed) & (too_slow_start | frozen)


def beam_nan(env) -> torch.Tensor:
    asset = env.scene["robot"]
    return torch.isnan(asset.data.root_link_pos_w).any(dim=-1)


# --------------------------------------------------------------------------- #
# 指标（TensorBoard 用）
# --------------------------------------------------------------------------- #
def beam_progress_metric(env, start_dx: float, end_dx: float, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG):
    track = _track(env, start_dx, end_dx, asset_cfg)
    span = max(end_dx - start_dx, 1e-6)
    frac = ((track.x - start_dx) / span).clamp(0.0, 1.0)
    return frac


def beam_crossed_metric(env, start_dx: float, end_dx: float, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG):
    track = _track(env, start_dx, end_dx, asset_cfg)
    return track.crossed.float()


def beam_support_metric(
    env,
    sensor_name: str = "feet_ground_contact",
    half_width: float = 0.20,
    start_dx: float = 1.4,
    end_dx: float = 4.4,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
    track = _track(env, start_dx, end_dx, asset_cfg)
    contact, _z, wheel_y, _cz = _wheel_state(env, sensor_name, asset_cfg)
    inside = wheel_y.abs() <= half_width
    supported = (contact & inside).float().sum(dim=1) / float(len(LEG_ORDER))
    return supported * track.on_span.float()


# --------------------------------------------------------------------------- #
# 课程：按「是否过桥」升降地形难度
# --------------------------------------------------------------------------- #
def beam_levels(
    env,
    env_ids: torch.Tensor,
    start_dx: float,
    end_dx: float,
    promote_prob: float = 0.50,
    demote_after: int = 2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> dict[str, torch.Tensor]:
    """过桥则升级、从侧面掉落则降级；难度只改桥高（宽度恒定 0.40 m）。"""
    track = _track(env, start_dx, end_dx, asset_cfg)
    terrain = env.scene.terrain
    levels = terrain.terrain_levels

    crossed = track.ever_crossed[env_ids]
    fell = track.ever_fell[env_ids]
    fall_counter = getattr(env, "_beam_fall_counter", None)
    if fall_counter is None:
        fall_counter = torch.zeros_like(levels)
        env._beam_fall_counter = fall_counter

    up = crossed & (torch.rand_like(levels[env_ids].float()) < promote_prob)
    fall_counter[env_ids] = torch.where(
        fell & ~crossed, fall_counter[env_ids] + 1, torch.zeros_like(fall_counter[env_ids])
    )
    down = (fall_counter[env_ids] >= demote_after) & ~crossed

    # 等级必须夹在 [0, 地形行数-1]：越界索引 terrain_origins 会让 warp 内核
    # 读到非法地址，表现为「device-side assert triggered」（2026-12-05 实测，
    # low 阶段过桥太快，等级一路涨到 10 就崩）。
    max_level = terrain.terrain_origins.shape[0] - 1
    levels[env_ids] = torch.clamp(
        levels[env_ids] + up.long() - down.long(), min=0, max=max_level
    )
    fall_counter[env_ids] = torch.where(down, torch.zeros_like(fall_counter[env_ids]), fall_counter[env_ids])

    terrain.terrain_levels = levels
    types = terrain.terrain_types
    safe_levels = levels[env_ids].clamp(min=0, max=max_level)
    terrain.env_origins[env_ids] = terrain.terrain_origins[safe_levels, types[env_ids]]

    mean_level = levels.float().mean().item()
    _log(env, "Curriculum/beam_level", mean_level)
    return {
        "mean": levels.float().mean(),
        "max": levels.float().max().clamp(min=1),
    }