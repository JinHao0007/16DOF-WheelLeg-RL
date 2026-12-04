"""诊断「卡在桥入口」：逐步打印四轮世界坐标与桥体几何范围。

为什么单独写一个：trace_policy 只打印机体状态，看不出轮子到底踩在哪、
桥面在什么位置。怀疑几何错位或轮子挂桥棱时，用这个脚本对一次。

用法：

    python tools/diag_stall.py --checkpoint <pt> --height 0.02 --width 0.58 --steps 260
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT / "tools"))

import robot  # noqa: F401  注册任务
from mjlab.envs import ManagerBasedRlEnv
from trace_policy import _MlpActor, _actor_obs, _build_env, _fired_terminations

TASK_ID = "Robot-SingleBeam-RC-v0"
WHEEL_NAMES = ("FR_wheel_Link", "FL_wheel_Link", "RL_wheel_Link", "RR_wheel_Link")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--height", type=float, default=0.02)
    ap.add_argument("--width", type=float, default=None)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--interval", type=int, default=25)
    args = ap.parse_args()

    cfg, sub = _build_env(args.height, args.width)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    m = env.sim.mj_model
    bodies = [i for i in range(m.nbody) if m.body(i).name == "terrain"]
    del bodies
    for g in range(m.ngeom):
        name = m.geom(g).name
        if name.startswith("terrain_") and m.geom(g).size[2] > 0.005 and m.geom(g).size[0] < 2.0:
            print(
                f"[桥体] {name} center=({m.geom_pos[g][0]:+.3f},{m.geom_pos[g][1]:+.3f},"
                f"{m.geom_pos[g][2]:+.3f}) half=({m.geom_size[g][0]:.3f},"
                f"{m.geom_size[g][1]:.3f},{m.geom_size[g][2]:.3f})"
            )

    obs, _ = env.reset()
    asset = env.scene["robot"]
    ids = asset.find_bodies(WHEEL_NAMES, preserve_order=True)[0]
    origin = env.scene.env_origins[0].detach().cpu()
    print(f"[出生] env_origin=({origin[0]:+.3f},{origin[1]:+.3f},{origin[2]:+.3f}) 桥高={args.height} m")
    actor = _MlpActor(args.checkpoint)
    for step in range(args.steps):
        a = actor(_actor_obs(obs)).clamp(-1.0, 1.0)
        obs, _, term, trunc, _ = env.step(a)
        if step % args.interval == 0 or bool(term.any()):
            pos = asset.data.body_link_pos_w[0, ids].detach().cpu()
            root = asset.data.root_link_pos_w[0].detach().cpu()
            cells = " | ".join(
                f"{name[:2]} x{row[0] - origin[0].item():+.2f} y{row[1]:+.2f} z{row[2]:+.3f}"
                for name, row in zip(WHEEL_NAMES, pos.tolist())
            )
            print(f"step {step:4d} dx={root[0].item() - origin[0].item():+.2f} bz={root[2].item():+.3f}  {cells}")
            if bool(term.any()):
                print("[终止]", _fired_terminations(env))
                break
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())