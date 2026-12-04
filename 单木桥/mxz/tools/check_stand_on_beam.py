"""物理体检：让机器人以 45/90 参考站姿直接站在木桥正中，零动作保持 5 s。

这是「地形 + 模型 + 接触参数」三者是否自洽的最直接检查：
    * 如果能站住 —— 说明 400 mm 桥面 + 54 mm 胎宽（胎面内侧压住约 21 mm）
      在物理上确实可支撑，训练只是学「把四轮压在这 21 mm 上」；
    * 如果站不住 —— 说明桥面接触参数/轮子碰撞体有问题，先修地形再谈训练。

用法：
    python tools/check_stand_on_beam.py            # 满难度 10 cm
    python tools/check_stand_on_beam.py 0.06       # 指定桥高
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import robot  # noqa: E402,F401  (触发任务注册)
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

TASK_ID = "Robot-SingleBeam-RC-v0"
# patch 内桥体起点 2.0 m、桥长 3.0 m -> 桥心 3.5 m。
BEAM_CENTER_X = 3.5
STAND_BASE_HEIGHT = 0.3362


def main(height: float = 0.10, steps: int = 250) -> int:
    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = 1
    cfg.scene.terrain.num_envs = 1
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows = 1
    gen.num_cols = 1
    gen.curriculum = False
    gen.difficulty_range = (1.0, 1.0)
    sub = gen.sub_terrains["single_beam"]
    sub.spawn_x = BEAM_CENTER_X      # 出生点直接放在桥面正中
    sub.beam_height_range = (height, height)
    cfg.curriculum = {}

    # 出生高度要抬到桥面以上，否则会直接插进桥体。
    init = cfg.scene.entities["robot"].init_state
    init.pos = (float(init.pos[0]), float(init.pos[1]), STAND_BASE_HEIGHT + height)

    env = ManagerBasedRlEnv(cfg, device="cpu")
    env.reset()
    robot_asset = env.scene["robot"]
    zero = torch.zeros(env.scene.num_envs, env.action_manager.total_action_dim)

    print("=" * 72)
    print(f"站桥体检：桥高 {height * 100:.0f} cm，参考站姿零动作保持 {steps * env.step_dt:.1f} s")
    print("=" * 72)

    survived = 0
    z_hist: list[float] = []
    for step in range(steps):
        env.step(zero)
        z = float((robot_asset.data.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2]).item())
        z_hist.append(z)
        if step % 50 == 0 or step == steps - 1:
            found = env.scene["feet_ground_contact"].data.found
            n_contact = int((found > 0.5).sum().item())
            print(f"  step {step:4d}  t={step * env.step_dt:4.2f}s  base_z={z:+.3f} m  "
                  f"触地轮数={n_contact}")
        survived = step

    # 统计最后 1 s 的高度抖动，判断是「稳站」还是「缓慢下陷」。
    tail = z_hist[-50:]
    drift = tail[-1] - tail[0]
    print()
    print(f"末段 1 s 高度漂移 {drift * 1000:+.1f} mm（|漂移| < 20 mm 视为稳站）")
    terminated = env.termination_manager
    active = {name: bool(terminated.get_term(name).any()) for name in terminated.active_terms}
    fired = [k for k, v in active.items() if v]
    env.close()

    ok = abs(drift) < 0.020 and not fired
    print(f"最终 base_z {z_hist[-1]:.3f} m，触发终止项：{fired or '无'}")
    print()
    print("[OK] 参考站姿可以站在桥面上" if ok else "[FAIL] 站不住，先检查桥面接触参数/轮子碰撞体")
    return 0 if ok else 1


if __name__ == "__main__":
    h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
    raise SystemExit(main(h))