"""Playback script entry point for the High Wall (高墙) task.

用法：

    # 用最新一次训练的模型可视化
    python scripts/play.py Robot-SingleBeam-RC-v0 --agent trained

    # 指定 checkpoint
    python scripts/play.py Robot-SingleBeam-RC-v0 --agent trained --checkpoint-file logs/rsl_rl/robot_single_beam_rc/YYYY-MM-DD_HH-MM-SS/model_XXXX.pt

    # 用随机策略 / 零动作查看环境
    python scripts/play.py Robot-SingleBeam-RC-v0 --agent random
    python scripts/play.py Robot-SingleBeam-RC-v0 --agent zero
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mjlab.scripts.play import main

if __name__ == "__main__":
    main()