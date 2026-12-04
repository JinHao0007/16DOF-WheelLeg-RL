"""按 2027 RC 规则校核单木桥地形：长度 / 宽度 / 高度 / 台阶面。

不用构建完整环境，直接调用 RCSingleBeamTerrainCfg.function()，
读回 box geom 的实际尺寸，避免「配置写对了但生成的石头不对」。

用法：
    python tools/check_beam_terrain.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robot.terrains.beam import RCSingleBeamTerrainCfg  # noqa: E402

BEAM_LENGTH = 3.0
BEAM_WIDTH = 0.40
BEAM_HEIGHT_RANGE = (0.02, 0.10)
PATCH_SIZE = (8.0, 1.6)
BEAM_START_X = 2.0
SPAWN_X = 0.6


def build_patch(difficulty: float):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    cfg = RCSingleBeamTerrainCfg(
        proportion=1.0,
        size=PATCH_SIZE,
        beam_length=BEAM_LENGTH,
        beam_width=BEAM_WIDTH,
        beam_height_range=BEAM_HEIGHT_RANGE,
        beam_start_x=BEAM_START_X,
        spawn_x=SPAWN_X,
    )
    out = cfg.function(float(difficulty), spec, np.random.default_rng(0))
    boxes = []
    for geom in spec.body("terrain").geoms:
        # make_plane 生成的是大尺寸 box，桥体是 3.0 x 0.40 的 box，按半尺寸区分。
        if geom.type != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        if abs(float(geom.size[0]) - BEAM_LENGTH / 2) < 1e-3 and abs(float(geom.size[1]) - BEAM_WIDTH / 2) < 1e-3:
            boxes.append(geom)
    return out, boxes


def main() -> int:
    failures: list[str] = []
    print("=" * 72)
    print("单木桥地形规则校核（ROBOCON 2027 足式机器人挑战赛）")
    print("=" * 72)
    print(f"规则：桥长 {BEAM_LENGTH:.2f} m / 桥宽 {BEAM_WIDTH:.2f} m / 桥高 0.10 m")
    print()

    for difficulty, expect_h in ((0.0, 0.02), (0.5, 0.06), (1.0, 0.10)):
        out, boxes = build_patch(difficulty)
        if len(boxes) != 1:
            failures.append(f"difficulty={difficulty}: 期望 1 个桥体 box，实际 {len(boxes)}")
            continue
        box = boxes[0]
        # MjSpec.geom.size 是半尺寸。
        length, width, height = (float(v) * 2.0 for v in box.size)
        top = float(box.pos[2]) + float(box.size[2])
        cx = float(box.pos[0])
        cy = float(box.pos[1])
        gap = abs(float(out.origin[1]) - cy)
        print(
            f"difficulty={difficulty:.1f}  长={length:.3f} m  宽={width:.3f} m  "
            f"高={height:.3f} m  桥面顶 z={top:.3f}  桥心=({cx:.2f},{cy:.2f})  "
            f"出生点 y 偏差={gap:.3f} m"
        )
        if abs(length - BEAM_LENGTH) > 1e-3:
            failures.append(f"difficulty={difficulty}: 桥长 {length:.3f} != {BEAM_LENGTH}")
        if abs(width - BEAM_WIDTH) > 1e-3:
            failures.append(f"difficulty={difficulty}: 桥宽 {width:.3f} != {BEAM_WIDTH}（规则要求恒为 0.40）")
        if abs(height - expect_h) > 1e-3:
            failures.append(f"difficulty={difficulty}: 桥高 {height:.3f} != 期望 {expect_h:.2f}")
        if abs(top - height) > 1e-4:
            failures.append(f"difficulty={difficulty}: 桥面顶 z={top:.3f} 与桥高 {height:.3f} 不符")
        if abs(cx - (BEAM_START_X + BEAM_LENGTH / 2)) > 1e-4:
            failures.append(f"difficulty={difficulty}: 桥心 x={cx:.3f} 与桥头 {BEAM_START_X} 不符")
        if gap > 1e-6:
            failures.append(f"difficulty={difficulty}: 出生点未正对桥面中线（偏差 {gap:.3f} m）")

    # 出生点距桥头必须是 1.4 m（BEAM_DX_START）。
    out, _ = build_patch(1.0)
    run_up = BEAM_START_X - float(out.origin[0])
    print(f"\n出生点 x={float(out.origin[0]):.2f} m，助跑距离（到桥头）={run_up:.2f} m")
    if abs(run_up - 1.4) > 1e-4:
        failures.append(f"助跑距离 {run_up:.3f} != 1.4 m")

    # 本机轮距 vs 桥宽 —— 这个差值是任务难点的来源，必须显式打出来。
    track = 0.4122
    tire_inner = track / 2 - 0.027
    print(
        f"本机轮距 {track:.4f} m，轮胎内缘 |y|={tire_inner:.4f} m，"
        f"桥面半宽 {BEAM_WIDTH / 2:.4f} m → 默认站姿每侧悬空 {tire_inner - BEAM_WIDTH / 2:+.4f} m"
    )

    print()
    if failures:
        print(f"[FAIL] 共 {len(failures)} 项不符合规则：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("[OK] 地形尺寸与 2027 RC 规则一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())