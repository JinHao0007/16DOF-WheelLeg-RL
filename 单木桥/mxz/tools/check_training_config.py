"""训练配置检查（训练前门禁，不建 env）。

    python tools/check_training_config.py

核对：
  - 2048 env / 20 s / 地形尺寸 / 桥的规则尺寸常量
  - U-346-v1 观测接线、A-16-v1 动作接线（只查键，不查维度）
  - 奖励/终止是否齐全（按「键是否存在」判断，方便后续调权重时不会误报）
  - 五个 BEAM_STAGE 的地形难度与巡航指令上限
  - play 覆盖
  - experiment / save_interval / max_iterations
"""

from __future__ import annotations

import os

from robot.config import env_cfgs as E
from robot.config.rl_cfg import single_beam_ppo_runner_cfg

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def _lin_x(cfg) -> tuple[float, float]:
    return tuple(cfg.commands["twist"].ranges.lin_vel_x)


# 训练真正依赖这些项；后续调权重/加减项时只改这里。
REQUIRED_REWARDS = (
    "forward_progress",
    "center_accuracy",
    "wheel_support",
    "edge_penalty",
    "base_height",
    "flat_orientation",
    "wheel_slip",
    "idle",
    "goal_reached",
    "is_terminated",
)
REQUIRED_TERMINATIONS = (
    "bad_orientation",
    "fell_off_side",
    "half_feet_on_floor",
    "fell_low",
    "goal_reached",
    "base_ground_contact",
)


def main() -> None:
    # 基础检查统一按 full 阶段构建，避免外部 BEAM_STAGE=flat 时课程/终止被关掉而误报。
    os.environ["BEAM_STAGE"] = "full"
    cfg = E.beam_env_cfg(play=False)

    print("\n===== 训练规模与地形 =====")
    check("num_envs == 2048", cfg.scene.num_envs == 2048, str(cfg.scene.num_envs))
    check("episode 20 s", cfg.episode_length_s == 20.0, str(cfg.episode_length_s))
    check("decimation 4", cfg.decimation == 4, str(cfg.decimation))
    gen = cfg.scene.terrain.terrain_generator
    check("terrain 8.0 x 1.6", tuple(gen.size) == (8.0, 1.6), str(tuple(gen.size)))
    check("beam length 3.0 (规则)", E.BEAM_LENGTH == 3.0, str(E.BEAM_LENGTH))
    check("beam width 0.40 (规则)", E.BEAM_WIDTH == 0.40, str(E.BEAM_WIDTH))
    check("beam height max 0.10 (规则)", E.BEAM_HEIGHT_MAX == 0.10, str(E.BEAM_HEIGHT_MAX))
    check("run-up 1.4 m", E.BEAM_DX_START == 1.4, str(E.BEAM_DX_START))
    check("bridge exit dx 4.4", E.BEAM_DX_END == 4.4, str(E.BEAM_DX_END))
    check("no terrain curriculum", cfg.curriculum == {}, str(cfg.curriculum))

    print("\n===== 观测 / 动作契约 =====")
    check("actor terms", len(cfg.observations["actor"].terms) > 0, ",".join(cfg.observations["actor"].terms))
    check("no raw height_scanner", "height_scanner" not in cfg.observations["actor"].terms)
    # 共用观测把 group 的 enable_corruption 固定为 False，训练噪声由
    # UnifiedPerception 内部按 cfg.unified_training 施加（10 Hz 采样 + ±3 cm）。
    check("train sensor noise on", bool(getattr(cfg, "unified_training", False)))
    check("unified action", "unified" in cfg.actions, ",".join(cfg.actions))
    robot = cfg.scene.entities["robot"]
    check("robot init z = 0.3362 (MXZ)", abs(float(robot.init_state.pos[2]) - 0.3362) < 1e-6,
          str(tuple(robot.init_state.pos)))
    feet_cfg = next(s for s in cfg.scene.sensors if s.name == "feet_ground_contact")
    check("wheel contact sensor has pos", "pos" in feet_cfg.fields, str(feet_cfg.fields))

    print("\n===== 奖励 / 终止 =====")
    for key in REQUIRED_REWARDS:
        check(f"reward {key}", key in cfg.rewards, f"w={getattr(cfg.rewards.get(key), 'weight', None)}")
    for key in REQUIRED_TERMINATIONS:
        check(f"termination {key}", key in cfg.terminations)
    print(f"  [INFO] 共 {len(cfg.rewards)} 项奖励 / {len(cfg.terminations)} 项终止")

    print("\n===== BEAM_STAGE =====")
    old_stage = os.environ.get("BEAM_STAGE")
    try:
        expected = {
            # stage: (difficulty_range, height_range, width_range, lin_vel_x)
            # 阶段内不再跑地形等级课程，每阶段一个固定难度（阶梯由阶段本身承担）
            "flat": ((0.0, 0.0), (0.0, 0.0), None, (0.40, 0.90)),
            "low": ((0.35, 0.35), (0.005, 0.030), (0.62, 0.52), (0.35, 0.70)),
            "mid": ((0.70, 0.70), (0.025, 0.060), (0.52, 0.44), (0.35, 0.70)),
            "full": ((0.90, 0.90), (0.050, 0.100), (0.44, 0.40), (0.35, 0.70)),
            "final": ((1.0, 1.0), (0.090, 0.100), None, (0.35, 0.72)),
        }
        for stage, (diff, h_rng, w_rng, lin_x) in expected.items():
            os.environ["BEAM_STAGE"] = stage
            s = E.beam_env_cfg(play=False)
            gen_s = s.scene.terrain.terrain_generator
            sub_s = gen_s.sub_terrains["single_beam"]
            check(f"{stage}: difficulty", tuple(gen_s.difficulty_range) == diff, str(gen_s.difficulty_range))
            check(f"{stage}: 桥高区间", tuple(sub_s.beam_height_range) == h_rng, str(sub_s.beam_height_range))
            check(f"{stage}: 桥宽区间", sub_s.beam_width_range == w_rng, str(sub_s.beam_width_range))
            check(f"{stage}: lin_vel_x", _lin_x(s) == lin_x, str(_lin_x(s)))
            if stage == "flat":
                check("flat: 规则类终止已关",
                      not {"half_feet_on_floor", "fell_off_side", "fell_low"} & set(s.terminations),
                      ",".join(k for k in ("half_feet_on_floor", "fell_off_side", "fell_low")
                               if k in s.terminations))
                check("flat: 无课程", s.curriculum == {}, str(s.curriculum))
            if stage == "final":
                check("final: 无课程", s.curriculum == {}, str(s.curriculum))
    finally:
        if old_stage is None:
            os.environ.pop("BEAM_STAGE", None)
        else:
            os.environ["BEAM_STAGE"] = old_stage

    print("\n===== play 覆盖 =====")
    p = E.beam_env_cfg(play=True)
    check("play episode huge", p.episode_length_s >= 1e8, str(p.episode_length_s))
    check("play 1 env", p.scene.num_envs == 1, str(p.scene.num_envs))
    check("play lin_vel_x", _lin_x(p) == (0.20, 0.80), str(_lin_x(p)))
    check("play sensor noise off", not bool(getattr(p, "unified_training", True)))
    check("play no push", "push_robot" not in p.events)
    check("play no curriculum", p.curriculum == {})
    check("play 固定满难度", tuple(p.scene.terrain.terrain_generator.difficulty_range) == (1.0, 1.0),
          str(p.scene.terrain.terrain_generator.difficulty_range))

    print("\n===== runner =====")
    r = single_beam_ppo_runner_cfg()
    check("experiment robot_single_beam_rc", r.experiment_name == "robot_single_beam_rc", r.experiment_name)
    check("save 100", r.save_interval == 100, str(r.save_interval))
    check("max 1000", r.max_iterations == 1000, str(r.max_iterations))
    check("num_steps 24", r.num_steps_per_env == 24, str(r.num_steps_per_env))

    print("\n" + "=" * 60)
    if failures:
        print(f"FAILED ({len(failures)}): " + "; ".join(failures))
        raise SystemExit(1)
    print("PASS: 训练配置检查通过")


if __name__ == "__main__":
    main()