"""Smoke test: build the single-beam env, check contract, step it, verify bridge geometry.

Runs on CPU too (mujoco-warp compiles its kernels for the CPU device, slowly).

    python tools/smoke_build_env.py

覆盖：
Robot-SingleBeam-RC-v0  U-346-v1 / A-16-v1 / 力矩 40-40-60-15 N·m / 25.1 kg
"""

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK_ID = "Robot-SingleBeam-RC-v0"
EXPECTED_OBS_DIM = {"actor": 346, "critic": 349}
EXPECTED_FORCES = np.array([40.0] * 8 + [60.0] * 4 + [15.0] * 4)  # hip+thigh 40 / calf 60 / wheel 15
EXPECTED_MASS = 25.1

#: 零动作“站立”回归检查：轮子必须和地面接触，否则机器人会穿地。
STAND_STEPS = 100
#: RC 标称站高 0.2922，允许 PD 下垂到 0.20 以上。
STAND_MIN_HEIGHT = 0.20

failed = []

cfg = load_env_cfg(TASK_ID)
cfg.scene.num_envs = 2
cfg.scene.terrain.num_envs = 2
if cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.terrain_generator.num_cols = 2
print(f"\n===== {TASK_ID} =====")
print("episode_length_s:", cfg.episode_length_s, "decimation:", cfg.decimation)
env = ManagerBasedRlEnv(cfg, device="cpu")
print("action dim:", env.action_manager.total_action_dim)
for name, term in env.action_manager._terms.items():
    targets = getattr(term, "target_names", "<by A-16-v1 contract>")
    print(f"  action term '{name}' ({term.action_dim}): {targets}")
for group, dim in env.observation_manager.group_obs_dim.items():
    print(f"  obs group '{group}': {dim}")
term_dims = env.observation_manager.group_obs_term_dim
for group, names in env.observation_manager.active_terms.items():
    for name, dim in zip(names, term_dims[group]):
        print(f"    {group}.{name}: {dim}")
print("  reward terms:", len(env.reward_manager.active_terms), "| termination terms:",
      len(env.termination_manager.active_terms))

for group_name, expected in EXPECTED_OBS_DIM.items():
    declared = tuple(env.observation_manager.group_obs_dim[group_name])
    total = 1
    for v in declared:
        total *= int(v)
    ok_dim = total == expected
    print(f"  obs dim contract {group_name}: {declared} -> {total} "
          f"({'OK' if ok_dim else f'FAILED, expected {expected}'})")
    if not ok_dim:
        failed.append(f"{group_name}=dim {total}!={expected}")

obs, _ = env.reset()
print("reset ok; actor:", tuple(obs["actor"].shape), "critic:", tuple(obs["critic"].shape))
for group_name, expected in EXPECTED_OBS_DIM.items():
    if tuple(obs[group_name].shape) != (env.num_envs, expected):
        failed.append(f"{group_name} reset shape {tuple(obs[group_name].shape)}")
    if not bool(torch.isfinite(obs[group_name]).all()):
        failed.append(f"{group_name} reset obs 有非有限值")

robot = env.scene["robot"]
origins = env.scene.env_origins.clone()
base_dx = (robot.data.root_link_pos_w[:, 0] - origins[:, 0]).tolist()
print("env_origins[0]:", [round(float(v), 3) for v in origins[0]])
print("base dx at reset:", [round(float(v), 3) for v in base_dx], "(应为 0 附近)")

# 力矩/质量契约（按值比对，不依赖执行器排列顺序）。
forcelimited = env.sim.mj_model.actuator_forcelimited
forcerange = env.sim.mj_model.actuator_forcerange
got_forces = np.sort(np.abs(np.asarray(forcerange)[:, 1]))
expected_forces = np.sort(EXPECTED_FORCES)
mass = float(env.sim.mj_model.body_mass.sum())
print(f"  actuator force range: {[float(r[1]) for r in forcerange]}")
print(f"  total mass: {mass:.3f} kg")
if any(int(v) != 1 for v in forcelimited) or not np.allclose(got_forces, expected_forces):
    failed.append(f"力矩限幅 {got_forces} != 契约 {expected_forces}")
    print(f"  FAILED: 力矩限幅 {got_forces} != 契约 {expected_forces}")
else:
    print("  actuator torque contract OK")
if abs(mass - EXPECTED_MASS) > 1e-5:
    failed.append(f"质量 {mass} != {EXPECTED_MASS}")
    print(f"  FAILED: 质量 {mass} != {EXPECTED_MASS}")

actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
rew_sum = 0.0
for _ in range(10):
    obs, rew, term, trunc, _ = env.step(actions)
    rew_sum += float(rew.mean())
print(f"10 steps ok; mean reward/step {rew_sum / 10:+.4f}; finite: "
      f"{bool(torch.isfinite(obs['actor']).all())}; "
      f"terminated: {int(term.sum())}, truncated: {int(trunc.sum())}")

term_total = 0
for _ in range(STAND_STEPS):
    obs, rew, term, trunc, _ = env.step(actions)
    term_total += int(term.sum())
heights = (robot.data.root_link_pos_w[:, 2] - origins[:, 2]).tolist()
min_h = min(heights)
ok = term_total == 0 and min_h > STAND_MIN_HEIGHT
print(f"  stand {STAND_STEPS} steps: {'OK' if ok else 'FAILED'}; "
      f"terminations={term_total}; base_z={[round(h, 3) for h in heights]}")
if not ok:
    failed.append(f"stand term={term_total} min_h={min_h:.3f}")
env.close()

if failed:
    print(f"\n失败项: {failed}")
    raise SystemExit(1)
print("\nall checks ok")
