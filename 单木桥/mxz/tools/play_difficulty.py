"""Play the wall task at a chosen terrain difficulty.

The stock mjlab play entry always uses the play config's full difficulty.
For staged checkpoints (flat/low/mid/high) we need to pin the terrain height
to the stage the policy was trained on.

Usage:
    python tools/play_difficulty.py Robot-SingleBeam-RC-v0 --difficulty 0.02 \
        --agent trained --checkpoint-file logs/.../model_700.pt --num-envs 1 --viewer native

`--difficulty` is consumed here; every other argument is passed through to
mjlab's play entry point.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Import the module (not main directly) so we can patch its config loader.
import mjlab.scripts.play as _play  # noqa: E402

_ORIGINAL_LOAD_ENV_CFG = _play.load_env_cfg


def _load_env_cfg_with_difficulty(task_id: str, play: bool = False):
    cfg = _ORIGINAL_LOAD_ENV_CFG(task_id, play=play)
    if play and cfg.scene.terrain is not None:
        difficulty = float(os.environ.get("PLAY_DIFFICULTY", "0.02"))
        cfg.scene.terrain.terrain_generator.difficulty_range = (
            difficulty,
            difficulty,
        )
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--difficulty", type=float, default=0.02)
    args, rest = parser.parse_known_args()
    os.environ["PLAY_DIFFICULTY"] = str(args.difficulty)
    print(f"[INFO] terrain difficulty pinned to {args.difficulty}")
    sys.argv = [sys.argv[0], *rest]
    _play.load_env_cfg = _load_env_cfg_with_difficulty
    _play.main()


if __name__ == "__main__":
    main()