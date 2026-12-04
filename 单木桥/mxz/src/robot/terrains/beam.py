"""按 2027 RC 规则搭建的单木桥地形。

规则（robocon_2027_rules_v2.0.pdf「足式机器人挑战赛 / 单木桥障碍」）：
    桥长 3000 mm，桥宽 400 mm，桥高 100 mm，桥面绿色水性漆，两端短边进出，
    桥与地面均为刚性平面，无护栏。宽度与高度是两条独立规格，不随难度变化。

与旧 venue 版的差异（旧版不符合规则，本文件替代它）：
    * 桥宽固定 0.40 m（旧版随难度收窄到 0.32 m，比本机轮距还窄）；
    * 桥高单独插值 0.02 -> 0.10 m（旧版高、宽绑在同一个 difficulty 上，
      且难度越高桥越矮，方向相反）；
    * 出生点横向偏差改由 reset 事件施加（±0.05 m），保证 mdp 里的 dy
      始终等于「相对桥面中线的横向偏移」，不会被地形 origin 偏移污染。

注意本机轮距 0.4122 m > 桥宽 0.40 m，但轮胎宽 54 mm，所以每个轮子仍有
约 21 mm 的胎面压在内侧桥面上（轮胎内缘 |y|≈0.179 m，桥面半宽 0.200 m）：
任务不是「踩不上去」，而是「横向容差只有 ±2 cm」，偏一点就整侧滑落。
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

# 桥面「绿色水性漆」；地面用中灰，便于在 viser 里看清桥面轮廓。
_COLOR_BEAM = (0.13, 0.55, 0.24, 1.0)
_COLOR_FLOOR = (0.42, 0.42, 0.42, 1.0)

# 木桥表面摩擦：规则只说绿色水性漆，未给数值；取值偏保守但不打滑。
_BEAM_FRICTION = (0.60, 0.01, 0.0001)
_FLOOR_FRICTION = (0.80, 0.01, 0.0001)

# 桥体是 30 mm 厚板压在地面上，两端短边是直棱（100 mm 台阶），
# 用偏硬的接触参数避免棱线处数值爆炸。
_BEAM_SOLREF = (0.02, 1.0)
_BEAM_SOLIMP = (0.90, 0.95, 0.001, 0.5, 2.0)


@dataclass(kw_only=True)
class RCSingleBeamTerrainCfg(SubTerrainCfg):
    """单木桥 patch。

    patch 尺寸 ``size=(长, 宽)``，长边沿 x。桥体居中摆在长边方向，
    出生点在其上一段平地上。
    """

    # 规则尺寸。
    beam_length: float = 3.0
    beam_width: float = 0.40
    # 桥宽课程：``(宽, 窄)``，按 difficulty 从宽插值到窄；None 表示固定 beam_width。
    # 本机轮距 0.4122 m > 规则桥宽 0.40 m，四个轮子不可能同时踩上桥面，
    # 所以低阶段先用 0.58~0.48 m 的宽桥把「上桥 + 走完」学会，再逐阶段收敛到 0.40。
    beam_width_range: tuple[float, float] | None = None
    # 高度按难度独立插值（低难度先练 2 cm 台阶，满难度 10 cm）。
    beam_height_range: tuple[float, float] = (0.02, 0.10)
    # 桥体起点在 patch 内的 x（出生点之前留出助跑距离）。
    beam_start_x: float = 2.0
    # 出生点：桥前 1.4 m 平地。横向偏差改由 reset 事件加（这样 mdp 里的
    # dy 始终等于「相对桥面中线的横向偏移」，不会被 origin 偏移污染）。
    spawn_x: float = 0.6
    spawn_y_jitter: float = 0.0

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        body = spec.body("terrain")
        geometries: list[TerrainGeometry] = []

        # 地面。
        for geom in make_plane(body, self.size, 0.0, center_zero=False):
            geom.friction[:] = _FLOOR_FRICTION
            geometries.append(TerrainGeometry(geom, _COLOR_FLOOR))

        level = float(np.clip(difficulty, 0.0, 1.0))
        lo, hi = self.beam_height_range
        height = lo + level * (hi - lo)

        half_len = 0.5 * self.beam_length
        if self.beam_width_range is None:
            width = self.beam_width
        else:
            w_wide, w_narrow = self.beam_width_range
            width = w_wide + level * (w_narrow - w_wide)
        half_wid = 0.5 * width
        cx = self.beam_start_x + half_len
        cy = 0.5 * self.size[1]

        if height > 1e-4:  # flat 阶段（桥高 0）不生成桥，纯平地行走
            geom = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(half_len, half_wid, 0.5 * height),
                pos=(cx, cy, 0.5 * height),
            )
            geom.friction[:] = _BEAM_FRICTION
            geom.solref[:] = _BEAM_SOLREF
            geom.solimp[:] = _BEAM_SOLIMP
            geometries.append(TerrainGeometry(geom, _COLOR_BEAM))

        # 出生点横向偏差：逼策略靠高度图找桥面中线，而不是出生就正对。
        yaw_limit = 0.0
        spawn_y = cy + float(rng.uniform(-1.0, 1.0)) * self.spawn_y_jitter
        spawn_yaw = float(rng.uniform(-1.0, 1.0)) * yaw_limit
        origin = np.array([self.spawn_x, spawn_y, 0.0], dtype=np.float64)
        del spawn_yaw  # 出生朝向统一为 0（x 正向），偏差只加在横向。
        return TerrainOutput(origin=origin, geometries=geometries)