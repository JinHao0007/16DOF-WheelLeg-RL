"""把一次训练的 tfevents 关键曲线画成一张 PNG（离线看曲线，不用开 TensorBoard）。

    python tools/plot_curves.py <run目录的完整路径> [-o docs/curves.png] [--raw]

--raw 不做滑动平均（默认用 0.6 权重的指数滑动平均，与 TensorBoard 的 Smoothing 0.6 相同）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_accumulator import (  # noqa: E402
    EventAccumulator,
)

# 中文标题需要 CJK 字体；Windows 自带微软雅黑，缺失时自动退回默认字体（标题会变方框）。
for _font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    try:
        matplotlib.font_manager.findfont(_font, fallback_to_default=False)
    except Exception:  # noqa: BLE001
        continue
    plt.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
    break
plt.rcParams["axes.unicode_minus"] = False

#: 4×3 的子图布局：每格一个标量，(子图标题, tag)
PANELS = [
    ("成功率：过墙+站稳 / 绕行 / 出赛道", [
        "Episode_Termination/goal_reached",
        "Episode_Termination/wall_bypassed",
        "Episode_Termination/off_course",
    ]),
    ("回合奖励 & 回合长度", ["Train/mean_reward", "Train/mean_episode_length"]),
    ("前进进度 & 速度跟踪", [
        "Episode_Reward/forward_progress",
        "Episode_Reward/track_lin_vel_x",
    ]),
    ("越墙质量：跳跃 / 落地恢复 / 对准", [
        "Episode_Reward/jump_quality",
        "Episode_Reward/landing_recovery",
        "Episode_Reward/center_accuracy",
    ]),
    ("姿态：站姿偏差惩罚 & 横向偏差惩罚", [
        "Episode_Reward/stance_pose",
        "Episode_Reward/corridor",
    ]),
    ("绕墙计数 & 轮子打滑", [
        "Episode_Metrics/walls_crossed",
        "Episode_Metrics/wheel_slip",
    ]),
    ("课程难度档位", ["Curriculum/terrain_levels/mean"]),
    ("指令速度上限（课程）", ["Curriculum/command_x_levels/x_range_max"]),
    ("摔倒类终止", [
        "Episode_Termination/bad_orientation",
        "Episode_Termination/base_ground_contact",
    ]),
    ("超时 & NaN", [
        "Episode_Termination/time_out",
        "Episode_Termination/nan_detection",
    ]),
    ("训练吞吐", ["Perf/total_fps"]),
    ("策略标准差", ["Policy/mean_std"]),
]


def smooth(values: list[float], weight: float = 0.6) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(out[-1] * weight + v * (1.0 - weight))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=str, help="run 目录（含 tfevents）")
    ap.add_argument("-o", "--out", type=str, default="")
    ap.add_argument("--raw", action="store_true", help="不平滑")
    args = ap.parse_args()

    run = Path(args.run)
    if not run.is_dir():
        print(f"不是目录：{run}")
        return 2
    out = Path(args.out) if args.out else run / "curves.png"

    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    tags = set(acc.Tags()["scalars"])

    fig, axes = plt.subplots(4, 3, figsize=(18, 14), constrained_layout=True)
    axes = axes.ravel()
    for idx, (title, names) in enumerate(PANELS):
        ax = axes[idx]
        for name in names:
            if name not in tags:
                continue
            events = acc.Scalars(name)
            steps = [e.step for e in events]
            vals = [e.value for e in events]
            if not args.raw and len(vals) > 5:
                vals = smooth(vals)
            label = name.split("/")[-1]
            ax.plot(steps, vals, linewidth=1.0, label=label)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

    for idx in range(len(PANELS), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"{run.name}   （Smoothing 0.6）", fontsize=12)
    fig.savefig(out, dpi=110)
    print(f"saved: {out}")
    print("tags in run:")
    for tag in sorted(tags):
        print("  ", tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())