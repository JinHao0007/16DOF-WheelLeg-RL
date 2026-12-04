"""给 mjlab checkpoint 打统一观测规范标签 U-346-v1。

    python tools/tag_checkpoint.py logs/rsl_rl/robot_single_beam_rc/<run>/model_1.pt

写入 ``saved["infos"]["obs_spec"]``（``infos`` 是 mjlab runner 已有的约定，不另造
``extras``）：

    {"OBS_SPEC_ID": "U-346-v1", "actor_dim": 346, "critic_dim": 349}

旧 330 维 checkpoint 不能冒充 U-346-v1：默认会检查 actor 第一层输入的 in_features，
不是 346 / 349 就拒绝写入并 exit 1；确实要打标（例如只是想记录旧模型）时加
``--allow-mismatch``。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

OBS_SPEC = {"OBS_SPEC_ID": "U-346-v1", "actor_dim": 346, "critic_dim": 349}


def _first_linear_in_features(state_dict) -> int | None:
    """取 state_dict 里第一个 2 维 weight 的输入维数（各 MLP 的输入层）。"""
    for key, value in state_dict.items():
        if key.endswith("weight") and value.ndim == 2:
            return int(value.shape[1])
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="给 checkpoint 打 U-346-v1 obs_spec 标签")
    parser.add_argument("checkpoint", type=Path, help="model_*.pt 路径")
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="即使网络输入维数不是 346/349 也写标签（默认拒绝，防止旧 330 模型误标）",
    )
    args = parser.parse_args()

    path = args.checkpoint
    if not path.is_file():
        print(f"[tag_checkpoint] 找不到 checkpoint: {path}", file=sys.stderr)
        return 1

    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict):
        print(f"[tag_checkpoint] checkpoint 不是 dict: {type(saved)}", file=sys.stderr)
        return 1

    actor_in = _first_linear_in_features(saved.get("actor_state_dict", {}))
    critic_in = _first_linear_in_features(saved.get("critic_state_dict", {}))
    print(f"[tag_checkpoint] {path}")
    print(f"  iter: {saved.get('iter')}")
    print(f"  actor 输入维数: {actor_in}   critic 输入维数: {critic_in}")
    print(f"  已有 infos 键: {sorted(saved.get('infos', {}).keys())}")

    expected = (OBS_SPEC["actor_dim"], OBS_SPEC["critic_dim"])
    if (actor_in, critic_in) != expected and not args.allow_mismatch:
        print(
            f"[tag_checkpoint] 拒绝打标：网络输入 ({actor_in}, {critic_in}) != 规范 {expected}。\n"
            f"  旧 330/333 checkpoint 不兼容 U-346-v1；确认要标旧模型请加 --allow-mismatch。",
            file=sys.stderr,
        )
        return 1

    infos = saved.get("infos")
    if infos is None:
        infos = {}
        saved["infos"] = infos
    if not isinstance(infos, dict):
        print(f"[tag_checkpoint] infos 不是 dict: {type(infos)}", file=sys.stderr)
        return 1

    infos["obs_spec"] = dict(OBS_SPEC)
    torch.save(saved, path)

    print(f"  已写入 infos['obs_spec'] = {OBS_SPEC}")
    print("[tag_checkpoint] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())