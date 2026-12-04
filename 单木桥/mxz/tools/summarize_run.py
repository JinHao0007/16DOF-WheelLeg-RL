"""把一次训练 run 的关键标量压成一张小表：每 500 轮反思时用。

用法：
    python tools\\summarize_run.py logs\\rsl_rl\\robot_single_beam_rc\\<时间戳>
    python tools\\summarize_run.py <run> --every 250

输出每行：标量名 | 起始 | 中点 | 末值 | 趋势（↑/↓/≈）。
只看 `TAGS` 里这几个，避免一次刷 41 个指标。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

TAGS: tuple[str, ...] = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Episode_Metrics/progress",
    "Episode_Metrics/crossed",
    "Episode_Metrics/wheel_support",
    "Episode_Termination/goal_reached",
    "Episode_Termination/fell_off_side",
    "Episode_Termination/half_feet_on_floor",
    "Episode_Termination/time_out",
    "Episode_Termination/bad_orientation",
    "Episode_Reward/forward_progress",
    "Episode_Reward/center_accuracy",
    "Episode_Reward/wheel_support",
    "Episode_Reward/edge_penalty",
    "Episode_Reward/base_height",
    "Episode_Reward/goal_reached",
    "Episode_Reward/is_terminated",
    "Curriculum/beam_level/mean",
    "Perf/total_fps",
)

#: 各标量的“越大越好 / 越小越好 / 中性”，趋势列只做提示
DIRECTION = {
    "Train/mean_reward": +1,
    "Train/mean_episode_length": +1,
    "Episode_Metrics/progress": +1,
    "Episode_Metrics/crossed": +1,
    "Episode_Metrics/wheel_support": +1,
    "Episode_Termination/goal_reached": +1,
    "Episode_Termination/fell_off_side": -1,
    "Episode_Termination/half_feet_on_floor": -1,
    "Episode_Termination/time_out": -1,
    "Episode_Termination/bad_orientation": -1,
    "Episode_Reward/forward_progress": +1,
    "Episode_Reward/center_accuracy": +1,
    "Episode_Reward/wheel_support": +1,
    "Episode_Reward/edge_penalty": +1,
    "Episode_Reward/base_height": -1,
    "Episode_Reward/goal_reached": +1,
    "Episode_Reward/is_terminated": +1,
    "Curriculum/beam_level/mean": +1,
    "Perf/total_fps": 0,
}


def find_event_file(run_dir: Path) -> Path:
    files = sorted(run_dir.glob("events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"[错误] {run_dir} 里没有 tfevents 文件")
    return files[-1]


def load_scalars(event_file: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    acc.Reload()
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in acc.Tags().get("scalars", []):
        out[tag] = [(e.step, float(e.value)) for e in acc.Scalars(tag)]
    return out


def fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:8.1f}"
    if abs(value) >= 1:
        return f"{value:8.2f}"
    return f"{value:8.3f}"


def pick(points: list[tuple[int, float]], idx: int) -> float:
    if not points:
        return float("nan")
    idx = max(0, min(idx, len(points) - 1))
    return points[idx][1]


def trend(first: float, last: float, direction: int) -> str:
    if direction == 0 or first != first or last != last:
        return " "
    diff = last - first
    scale = max(abs(first), 1e-6)
    if abs(diff) / scale < 0.02:
        return "≈"
    return "↑" if diff * direction > 0 else "↓"


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="压缩一次 run 的关键标量")
    parser.add_argument("run", help="run 目录，例如 logs\\rsl_rl\\robot_single_beam_rc\\2026-12-03_19-00-00")
    parser.add_argument("--every", type=int, default=0, help="每隔多少迭代取一个点（0=起始/中点/末值）")
    parser.add_argument("--top", type=int, default=0, help="只看前 N 个标签（调试用）")
    parser.add_argument("--all", action="store_true", help="打印 tfevents 里全部标量的末值")
    args = parser.parse_args(list(argv) if argv is not None else None)

    run_dir = Path(args.run)
    if not run_dir.is_dir():
        raise SystemExit(f"[错误] 不是目录: {run_dir}")
    scalars = load_scalars(find_event_file(run_dir))

    if args.all:
        for tag in sorted(scalars):
            pts = scalars[tag]
            if pts:
                print(f"{tag:52s} iter={pts[-1][0]:6d}  {fmt(pts[-1][1])}")
        return 0

    tags = [t for t in TAGS if t in scalars]
    missing = [t for t in TAGS if t not in scalars]
    if args.top:
        tags = tags[: args.top]

    print(f"run: {run_dir.name}   标量数: {len(scalars)}   tfevents: {find_event_file(run_dir).name}")
    print(f"{'标量':52s} {'起始':>8s} {'中点':>8s} {'末值':>8s}  趋势")
    print("-" * 92)
    for tag in tags:
        pts = scalars[tag]
        n = len(pts)
        first = pick(pts, 0)
        mid = pick(pts, n // 2)
        last = pick(pts, n - 1)
        print(f"{tag:52s} {fmt(first)} {fmt(mid)} {fmt(last)}   {trend(first, last, DIRECTION.get(tag, 0))}")
    if missing:
        print(f"\n[提示] 本 run 没有这些标量: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
