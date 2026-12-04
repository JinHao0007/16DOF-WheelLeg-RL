"""执行器与零动作标定（训练前门禁）。

    python tools/check_actuators.py

覆盖：
  1. 零动作站立 5 s：不终止、观测有限、base 高度稳定
  2. 腿部位置执行器阶跃：稳态跟踪误差 < 0.08 rad
  3. 轮子速度执行器阶跃：稳态跟踪误差 < 0.5 rad/s
  4. 全程无 NaN

执行器台架用 env 的真实模型（含 mjlab 生成的 16 个执行器），
但关闭重力、钳住 base，只测关节跟踪。
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from robot import naming

TASK_ID = "Robot-SingleBeam-RC-v0"
STAND_STEPS = 250  # 5 s @ 50 Hz
POS_STEPS = 500    # 2.5 s @ 200 Hz physics
WHEEL_STEPS = 300

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def _actuator_joint(m: mujoco.MjModel, i: int) -> str:
    jid = int(m.actuator_trnid[i, 0])
    return m.joint(jid).name.split("/")[-1]


def _joint_id(m: mujoco.MjModel, name: str) -> int:
    """env 模型里的关节名带 ``robot/`` 前缀，standalone spec 不带。"""
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{name}")
    if jid < 0:
        raise KeyError(f"joint not found: {name}")
    return jid


def _joint_qpos_adr(m: mujoco.MjModel, name: str) -> int:
    return int(m.jnt_qposadr[_joint_id(m, name)])


def _joint_dof_adr(m: mujoco.MjModel, name: str) -> int:
    return int(m.jnt_dofadr[_joint_id(m, name)])


def _build_env():
    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = 1
    cfg.scene.terrain.num_envs = 1
    if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.num_rows = 1
        cfg.scene.terrain.terrain_generator.num_cols = 1
    return ManagerBasedRlEnv(cfg, device="cpu")


print("\n===== 1. zero action stand (5 s) =====")
env = _build_env()
obs, _ = env.reset()
zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
terminated = 0
heights = []
for _ in range(STAND_STEPS):
    obs, _rew, term, _trunc, _ = env.step(zero)
    terminated += int(term.sum())
    heights.append(float(env.scene["robot"].data.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2]))
finite_obs = bool(torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all())
h = np.asarray(heights)
check("no termination", terminated == 0, f"terminations={terminated}")
check("obs finite", finite_obs)
check("base height stable",
      naming.STAND_BASE_HEIGHT - 0.030 <= h.min() <= h.max() <= naming.STAND_BASE_HEIGHT + 0.010,
      f"z=[{h.min():.3f}, {h.max():.3f}] ref={naming.STAND_BASE_HEIGHT:.4f}")

# ---------------------------------------------------------------------------
# 2/3. actuator bench on the real env model
# ---------------------------------------------------------------------------
m = env.sim.mj_model
print("\n===== 2. actuator bench (gravity off, base clamped) =====")
print(f"  model: nq={m.nq} nv={m.nv} nu={m.nu} dt={m.opt.timestep:.4f}")

old_gravity = m.opt.gravity.copy()
old_disable = int(m.opt.disableflags)
m.opt.gravity[:] = 0.0
# 台架只测执行器：关掉接触，避免“钳住 base + 轮子压地”把腿顶住。
m.opt.disableflags = old_disable | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

# 目标：站姿 + 小阶跃（保持同号，不改变腿型）
delta = {"hip": 0.05, "thigh": 0.12, "calf": 0.12}
target = {}
for name, value in naming.STAND_JOINT_POS_BY_NAME.items():
    for part in delta:
        if name.endswith(f"_{part}_joint"):
            target[name] = value + delta[part]
            break
    else:
        target[name] = 0.0

d = mujoco.MjData(m)
mujoco.mj_resetData(m, d)
d.qpos[2] = naming.STAND_BASE_HEIGHT
d.qpos[3] = 1.0
for name, value in naming.STAND_JOINT_POS_BY_NAME.items():
    d.qpos[_joint_qpos_adr(m, name)] = value
d.ctrl[:] = 0.0
for i in range(m.nu):
    name = _actuator_joint(m, i)
    d.ctrl[i] = target.get(name, 0.0)
mujoco.mj_forward(m, d)

for _ in range(POS_STEPS):
    mujoco.mj_step(m, d)
    d.qpos[0:3] = (0.0, 0.0, naming.STAND_BASE_HEIGHT)
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    d.qvel[0:6] = 0.0

pos_err = {}
for name, value in target.items():
    if name.endswith("_wheel_joint"):
        continue
    pos_err[name] = abs(float(d.qpos[_joint_qpos_adr(m, name)]) - value)
max_err = max(pos_err.values())
worst = sorted(pos_err.items(), key=lambda kv: -kv[1])[:3]
print("  worst:", [(k, round(v, 4)) for k, v in worst])
check("leg position tracking", max_err < 0.08, f"max|err|={max_err:.4f} rad")
check("position finite", bool(np.isfinite(d.qpos).all()))

# 轮速：只给 4 个轮子 5 rad/s
print("\n===== 3. wheel velocity step =====")
mujoco.mj_resetData(m, d)
d.qpos[2] = naming.STAND_BASE_HEIGHT
d.qpos[3] = 1.0
for name, value in naming.STAND_JOINT_POS_BY_NAME.items():
    d.qpos[_joint_qpos_adr(m, name)] = value
d.ctrl[:] = 0.0
for i in range(m.nu):
    if _actuator_joint(m, i).endswith("_wheel_joint"):
        d.ctrl[i] = 5.0
mujoco.mj_forward(m, d)
for _ in range(WHEEL_STEPS):
    mujoco.mj_step(m, d)
    d.qpos[0:3] = (0.0, 0.0, naming.STAND_BASE_HEIGHT)
    d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    d.qvel[0:6] = 0.0

wheel_err = {}
for name in naming.WHEEL_JOINT_NAMES:
    wheel_err[name] = abs(float(d.qvel[_joint_dof_adr(m, name)]) - 5.0)
max_wheel_err = max(wheel_err.values())
print("  wheel v:", {k: round(float(d.qvel[_joint_dof_adr(m, k)]), 3) for k in naming.WHEEL_JOINT_NAMES})
check("wheel velocity tracking", max_wheel_err < 0.5, f"max|err|={max_wheel_err:.3f} rad/s")
check("wheel finite", bool(np.isfinite(d.qvel).all()))

m.opt.gravity[:] = old_gravity
m.opt.disableflags = old_disable
env.close()

print("\n" + "=" * 60)
if failures:
    print(f"FAILED ({len(failures)}): " + "; ".join(failures))
    raise SystemExit(1)
print("PASS: 零动作与执行器标定通过")