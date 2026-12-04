"""在训练同款环境上实测「到底有没有过桥」，绕开 TensorBoard 指标口径的歧义。

用法：
    python tools/probe_crossing.py --checkpoint <path> [--envs 16] [--steps 700]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

os.environ.setdefault("BEAM_STAGE", "low")

import robot  # noqa: E402,F401  注册任务
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

TASK_ID = "Robot-SingleBeam-RC-v0"
SCALES = (0.125, 0.25, 0.25)
WHEEL = 10.0


def load_policy(path: str, device: torch.device):
    data = torch.load(path, map_location=device, weights_only=False)
    sd = data["actor_state_dict"]
    dims = [512, 256, 128, 16]
    idx = 0
    weights = []
    while f"mlp.{idx}.weight" in sd:
        weights.append((sd[f"mlp.{idx}.weight"], sd[f"mlp.{idx}.bias"]))
        idx += 2
    print(f"[INFO] {len(weights)} 层 MLP，输出维 {weights[-1][0].shape[0]}")
    mean_std = sd.get("std")
    if mean_std is not None:
        print(f"[INFO] policy std: mean={mean_std.mean().item():.3f}")

    def act(obs):
        x = obs
        for i, (w, b) in enumerate(weights):
            x = x @ w.T + b
            if i < len(weights) - 1:
                x = torch.nn.functional.elu(x)
        return torch.clamp(x, -1.0, 1.0)

    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = args.envs
    cfg.scene.terrain.num_envs = args.envs
    cfg.scene.terrain.terrain_generator.num_rows = 1
    cfg.scene.terrain.terrain_generator.num_cols = 1
    device = os.environ.get("PROBE_DEVICE", "cpu")
    import warp as wp

    wp.init()
    env = ManagerBasedRlEnv(cfg, device=device)
    act = load_policy(args.checkpoint, device)

    obs, _ = env.reset()
    group = "actor"
    gen = next(iter(cfg.scene.terrain.terrain_generator.sub_terrains.values()))
    print(
        f"[INFO] stage={os.environ.get('BEAM_STAGE')} "
        f"height={gen.beam_height_range} width={gen.beam_width_range} "
        f"difficulty={cfg.scene.terrain.terrain_generator.difficulty_range} envs={args.envs}"
    )

    origin = env.scene.env_origins[:, 0].clone()
    max_dx = torch.zeros(args.envs, device=device)
    crossed_any = torch.zeros(args.envs, dtype=torch.bool, device=device)
    goals = 0
    rewards_acc = torch.zeros(args.envs, device=device)

    for step in range(args.steps):
        acting = obs[group]
        if isinstance(acting, dict):
            acting = acting["policy"]
        with torch.no_grad():
            actions = act(acting)
        obs, rewards, terminated, truncated, extras = env.step(actions)
        rewards_acc += rewards

        root = env.scene["robot"].data.root_link_pos_w
        dx = root[:, 0] - origin
        max_dx = torch.maximum(max_dx, dx)

        for i in range(args.envs):
            if dx[i] > 4.55 and not crossed_any[i]:
                crossed_any[i] = True
                goals += 1

    print("\n===== 实测结果 =====")
    print(f"过桥环境数：{int(crossed_any.sum())}/{args.envs}（首次越线计一次，含重复触发前）")
    print(f"max_dx: mean={max_dx.mean().item():.2f} min={max_dx.min().item():.2f} max={max_dx.max().item():.2f}")
    print(f"累计奖励均值：{rewards_acc.mean().item():.1f}（{args.steps} 步）")
    print(f"raw obs dict keys: {list(obs.keys()) if isinstance(obs, dict) else type(obs)}")


if __name__ == "__main__":
    main()