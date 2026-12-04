"""单木桥任务冒烟测试：能否建环境、观测/动作维度、物理契约、能否走几步。

用法（项目根目录）：
    .\run_smoke.ps1
或
    $env:PYTHONPATH="<项目>\src"; python tools\smoke_beam.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

TASK_ID = "Robot-SingleBeam-RC-v0"
NUM_ENVS = 8


def _report(name: str, value) -> None:
    print(f"  {name:<28} {value}")


def main() -> int:
    import robot  # noqa: F401  触发任务注册

    print(f"[1] 加载配置 {TASK_ID} (BEAM_STAGE={os.environ.get('BEAM_STAGE', '(default)')})")
    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = NUM_ENVS
    cfg.scene.terrain.num_envs = NUM_ENVS
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows = 4
    gen.num_cols = 1

    print("[2] 构建环境")
    env = ManagerBasedRlEnv(cfg, device="cpu")

    print("[3] 观测 / 动作维度")
    om = env.observation_manager
    dims = {}
    for group in ("actor", "critic"):
        try:
            dims[group] = om.group_obs_dim[group]
        except Exception:
            try:
                dims[group] = om.group_obs_term_dim[group]
            except Exception:
                dims[group] = "?"
    _report("obs dims", dims)
    try:
        _report("action terms", list(env.action_manager.active_terms))
        _report("total action dim", env.action_manager.total_action_dim)
    except Exception as exc:  # pragma: no cover
        _report("action manager", f"读取失败: {exc}")

    model = None
    for attr in ("mj_model",):
        model = getattr(env.sim, attr, None) or getattr(env, attr, None)
        if model is not None:
            break
    if model is not None:
        _report("nq / nu", f"{model.nq} / {model.nu}")
        _report("总质量 (kg)", float(model.body_mass.sum()))
        fr = model.actuator_forcerange
        _report("力矩范围 (N·m)", sorted({round(float(x), 1) for x in fr.reshape(-1)}))
    _report("decimation / step_dt", f"{cfg.decimation} / {cfg.decimation * cfg.sim.mujoco.timestep:.3f} s")

    terrain = env.scene.terrain
    _report("terrain levels", tuple(terrain.terrain_levels.shape))
    _report("env_origins[0]", terrain.env_origins[0].tolist())

    print("[4] 空动作走 20 步")
    env.reset()
    obs, _ = env.reset()
    total_reward = torch.zeros(NUM_ENVS)
    for _ in range(20):
        action = torch.zeros(NUM_ENVS, env.action_manager.total_action_dim)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    asset = env.scene["robot"]
    base_z = (asset.data.root_link_pos_w[:, 2] - terrain.env_origins[:, 2]).tolist()
    _report("base 相对高度 (m)", [round(v, 3) for v in base_z[:4]])
    _report("20 步累计奖励", [round(float(v), 2) for v in total_reward[:4]])
    _report("terminated/truncated", f"{int(terminated.sum())}/{int(truncated.sum())}")

    env.close()
    print("[OK] 冒烟通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())