"""无窗口追踪策略行为：把一次 episode 的逐步状态打到控制台。

为什么需要它：TensorBoard 只告诉你「哪里失败了」，不会告诉你「在哪一刻、
离桥中线多远、轮子踩没踩到桥面」。训练怀疑卡住时，用它把一集拆开看。

用法：

    # 用某个 checkpoint，看 10 cm 桥，跑 20 s
    python tools/trace_policy.py --checkpoint logs/rsl_rl/robot_single_beam_rc/<stamp>/model_2999.pt

    # 指定桥高 0.02 m、每 0.25 s 打一行
    python tools/trace_policy.py --checkpoint <pt> --height 0.02 --interval 13

    # 随机策略做对照
    python tools/trace_policy.py --random --height 0.02
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

import robot  # noqa: F401  注册任务
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK_ID = "Robot-SingleBeam-RC-v0"


class _MlpActor:
    """按 rsl_rl 的 actor 结构重建推理网络（512/256/128，elu 激活）。"""

    def __init__(self, ckpt_path: str, device: str = "cpu"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt["actor_state_dict"]
        self.extras = ckpt.get("extras", {})
        self.iter = ckpt.get("iter")
        layers = [torch.nn.Linear(346, 512), torch.nn.ELU(),
                  torch.nn.Linear(512, 256), torch.nn.ELU(),
                  torch.nn.Linear(256, 128), torch.nn.ELU(),
                  torch.nn.Linear(128, 16)]
        for i, mod in enumerate(layers):
            if isinstance(mod, torch.nn.Linear):
                key = f"mlp.{i}.weight"
                mod.weight.data.copy_(sd[key])
                mod.bias.data.copy_(sd[f"mlp.{i}.bias"])
        self.net = torch.nn.Sequential(*layers).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, obs) -> torch.Tensor:
        return self.net(obs.to(self.device))


class _ZeroActor:
    def __call__(self, obs) -> torch.Tensor:  # noqa: D401
        return torch.zeros((obs.shape[0], 16), device=obs.device)


class _RandomActor:
    def __call__(self, obs) -> torch.Tensor:  # noqa: D401
        return torch.clamp(torch.randn((obs.shape[0], 16), device=obs.device), -1.0, 1.0)


def _actor_obs(obs):
    if hasattr(obs, "keys"):
        try:
            return obs["actor"]
        except Exception:  # pragma: no cover
            pass
    return obs


def _fired_terminations(env) -> dict[str, bool]:
    """逐个调用终止项函数，返回真正触发的那些。

    ``env.termination_manager.compute()`` 返回的是合并后的 Tensor，不是 dict，
    所以这里直接遍历已注册的 term 求值。
    """
    manager = env.termination_manager
    fired: dict[str, bool] = {}
    for name in getattr(manager, "active_terms", ()):
        try:
            value = manager.get_term(name)
            if callable(value):
                value = value(env)
        except Exception as exc:  # pragma: no cover
            fired[name] = f"<err {exc}>"  # type: ignore[assignment]
            continue
        if bool(value.reshape(-1)[0]):
            fired[name] = True
    return fired


def _build_env(height: float | None, width: float | None = None):
    import os

    os.environ.setdefault("BEAM_STAGE", "full")
    cfg = load_env_cfg(TASK_ID, play=True)
    gen = cfg.scene.terrain.terrain_generator
    sub = gen.sub_terrains["single_beam"]
    if height is not None:
        sub.beam_height_range = (height, height)
    if width is not None:
        sub.beam_width = width
        sub.beam_width_range = None
    sub.spawn_y_jitter = 0.0
    gen.num_rows = 1
    gen.num_cols = 1
    cfg.scene.terrain.num_envs = 1
    cfg.scene.num_envs = 1
    cfg.curriculum = {}
    return cfg, sub


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--zero", action="store_true")
    ap.add_argument("--height", type=float, default=None, help="固定桥高 [m]")
    ap.add_argument("--width", type=float, default=None, help="固定桥宽 [m]（默认用规则 0.40）")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--interval", type=int, default=25, help="每多少步打一行（25 步 = 0.5 s）")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    cfg, sub = _build_env(args.height, args.width)
    height = args.height if args.height is not None else sub.beam_height_range[1]
    env = ManagerBasedRlEnv(cfg, device=args.device)

    if args.random:
        policy = _RandomActor()
    elif args.zero:
        policy = _ZeroActor()
    else:
        if args.checkpoint is None:
            raise SystemExit("需要 --checkpoint，或用 --random / --zero")
        policy = _MlpActor(args.checkpoint, args.device)

    obs, _ = env.reset()
    n = int(args.seconds / (cfg.decimation * cfg.sim.mujoco.timestep))
    asset = env.scene["robot"]
    sensor = env.scene["feet_ground_contact"]

    print(f"bridge height = {height:.3f} m, steps = {n}, interval = {args.interval}")
    print(f"{'step':>5} {'x_rel':>7} {'dy':>7} {'z':>7} {'vx':>7} {'contacts':>8} {'cz':>24} {'term':>5}")
    for step in range(n):
        action = policy(_actor_obs(obs))
        obs, _reward, terminated, truncated, _info = env.step(action)
        if step % args.interval == 0 or bool(terminated.any()):
            pos = asset.data.root_link_pos_w[0] - env.scene.env_origins[0]
            vel = asset.data.root_link_lin_vel_b[0]
            found = sensor.data.found
            if found.ndim == 3:
                found = found.any(dim=1)
            contact = (found[0] > 0.5)
            cpos = getattr(sensor.data, "pos", None)
            cz = "n/a"
            if cpos is not None and cpos.ndim == 3:
                z = cpos[0, :, 2] - env.scene.env_origins[0, 2]
                cz = " ".join(f"{v:+.3f}" for v in z.tolist())
            flag = "".join("X" if c else "." for c in contact.tolist())
            print(f"{step:5d} {pos[0]:+7.3f} {pos[1]:+7.3f} {pos[2]:+7.3f} {vel[0]:+7.3f} "
                  f"{flag:>8s} {cz:>24s} {int(bool(terminated[0])):5d}")
        if bool(terminated.any() | truncated.any()):
            fired = _fired_terminations(env)
            print(f"[episode end at step {step}] 终止项 = {fired}")
            break
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())