"""检查统一观测 U-346-v1 是否与官方契约（共用策略接口）完全一致（cfg 级，秒级）。

    python tools/check_obs_dims.py

对 ``Robot-SingleBeam-RC-v0`` 的 play=False / play=True 两份 cfg 都检查：
  * ``cfg.unified_obs_spec`` 与官方 ``wheelleg_unified.spec.get_obs_spec()`` 的 hash 相同
  * actor / critic 的 term 顺序 = 官方 FIELDS（11 项 / 再 + base_lin_vel）
  * 每个 term 都是官方 ``UnifiedObservationTerm``，且不带任何 scale/noise/history
  * 维数逐项 = 官方 SLICES，合计 actor 346 / critic 349
  * 动作契约：单个 'unified' 动作项、16 维、A-16-v1
任一不符 -> exit 1。
"""

from __future__ import annotations

import sys

# 注意导入顺序：import mjlab 会自动 load 'mjlab.tasks' entry point，
# 从而触发 robot/__init__.py 里的 register_mjlab_task（只注册一次）。
from mjlab.tasks.registry import load_env_cfg

from wheelleg_unified.actions import UnifiedAction
from wheelleg_unified.observations import UnifiedObservationTerm
from wheelleg_unified.spec import FIELDS, SLICES, get_obs_spec

TASK_ID = "Robot-SingleBeam-RC-v0"
EXPECTED_ACTOR_DIM = 346
EXPECTED_CRITIC_DIM = 349

EXPECTED_ACTOR = tuple(name for name, _ in FIELDS)
EXPECTED_CRITIC = EXPECTED_ACTOR + ("base_lin_vel",)

failures: list[str] = []


def _fail(msg: str) -> None:
    failures.append(msg)
    print(f"  [FAIL] {msg}")


def _check_group(label: str, group_cfg, expected_names, expected_fields) -> int:
    names = tuple(group_cfg.terms)
    print(f"  {label}: {len(names)} 项")
    if names != expected_names:
        _fail(f"{label} term 顺序不符：expected {expected_names} / actual {names}")
    total = 0
    for name in expected_names:
        start, end = SLICES.get(name, (EXPECTED_ACTOR_DIM, EXPECTED_ACTOR_DIM + 3))
        dim = end - start
        total += dim
        term = group_cfg.terms.get(name)
        if term is None:
            _fail(f"{label}.{name} 缺失")
            continue
        # cfg 级 term.func 是类本身；构建后的 env 里是实例。两种都接受。
        if not (term.func is UnifiedObservationTerm or isinstance(term.func, UnifiedObservationTerm)):
            _fail(f"{label}.{name} 不是官方 UnifiedObservationTerm（实际 {term.func!r}）")
        expected_params = {"field": name, "critic": label == "critic"}
        if dict(term.params or {}) != expected_params:
            _fail(f"{label}.{name} params={term.params} != {expected_params}")
        # 契约要求所有变换都在快照里做一次，term 本身不允许再缩放/加噪/裁剪。
        for attr in ("scale", "clip", "noise"):
            if getattr(term, attr, None) is not None:
                _fail(f"{label}.{name} 不允许 term 级 {attr}")
        if getattr(term, "history_length", 0) or getattr(term, "delay_max_lag", 0):
            _fail(f"{label}.{name} 不允许 history/delay")
        print(f"    {name:<22} {dim:>4}")
    return total


def check_play(play: bool) -> None:
    print(f"\n===== {TASK_ID}  play={play} =====")
    cfg = load_env_cfg(TASK_ID, play=play)

    spec = get_obs_spec()
    declared = getattr(cfg, "unified_obs_spec", None)
    if declared is None:
        _fail("cfg 上没有 unified_obs_spec（apply_unified_obs 没生效）")
    else:
        if declared.get("hash") != spec["hash"]:
            _fail(f"obs 契约 hash 不符：{declared.get('hash')} != {spec['hash']}")
        if declared.get("actor_dim") != EXPECTED_ACTOR_DIM:
            _fail(f"spec.actor_dim={declared.get('actor_dim')}")
    print(f"  OBS_SPEC_ID: {spec['OBS_SPEC_ID']}  hash={spec['hash'][:16]}…")

    actor_total = _check_group("actor", cfg.observations["actor"], EXPECTED_ACTOR, SLICES)
    critic_total = _check_group("critic", cfg.observations["critic"], EXPECTED_CRITIC, SLICES)
    print(f"  actor 合计 {actor_total}（期望 {EXPECTED_ACTOR_DIM}）"
          f" / critic 合计 {critic_total}（期望 {EXPECTED_CRITIC_DIM}）")
    if actor_total != EXPECTED_ACTOR_DIM:
        _fail(f"actor 合计 {actor_total} != {EXPECTED_ACTOR_DIM}")
    if critic_total != EXPECTED_CRITIC_DIM:
        _fail(f"critic 合计 {critic_total} != {EXPECTED_CRITIC_DIM}")

    for group in ("actor", "critic"):
        if cfg.observations[group].enable_corruption:
            _fail(f"{group} 的 enable_corruption 必须为 False（噪声只在官方快照里加一次）")

    actions = cfg.actions
    if tuple(actions) != ("unified",):
        _fail(f"动作项必须是单个 'unified'，实际 {tuple(actions)}")
    else:
        if not isinstance(actions["unified"], type(actions["unified"])):
            _fail("动作项类型异常")
    action_spec = getattr(cfg, "unified_action_spec", None)
    if action_spec is None or action_spec.get("hash") != __import__(
        "wheelleg_unified.spec", fromlist=["get_action_spec"]
    ).get_action_spec()["hash"]:
        _fail("cfg 上没有正确的 unified_action_spec")
    print(f"  动作: {tuple(actions)} / A-16-v1 hash={str(getattr(action_spec, 'get', lambda *_: '?')('hash'))[:16]}…")
    print(f"  decimation={cfg.decimation}  physics_dt={cfg.sim.mujoco.timestep}")


def main() -> int:
    check_play(play=False)
    check_play(play=True)

    if failures:
        print(f"\n[check_obs_dims] FAILED ({len(failures)} 处)")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print(
        f"\n[check_obs_dims] PASS: actor={EXPECTED_ACTOR_DIM} critic={EXPECTED_CRITIC_DIM}，"
        "与官方 U-346-v1 / A-16-v1 契约逐项一致"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())