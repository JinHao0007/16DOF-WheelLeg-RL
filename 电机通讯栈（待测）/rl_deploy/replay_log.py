"""回放/分析一份控制日志（logger.py 写出的 CSV）。

回答现场最常问的几个问题：
  * 软起动有没有生效（kp 是不是从 12.5% 爬到 50）
  * 哪些关节"想动但没动"（target 与 pos 的偏差最大的是哪几个）
  * 力矩有没有顶到限幅、温度有没有逼近红线
  * 姿态什么时候开始歪（grav_z 从 -1 往上跑 = 在倒）
  * 动作是否长期饱和（|act| 接近 1 = 模型在喊"我没招了"）

用法：
    python replay_log.py logs/demo.csv
    python replay_log.py logs/demo.csv --at 120 --window 20
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass


def load(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def f(row: Dict[str, str], key: str) -> float:
    try:
        return float(row.get(key) or 0.0)
    except ValueError:
        return 0.0


def summarize(rows: List[Dict[str, str]]) -> None:
    if not rows:
        print("[错误] 日志为空")
        return
    n = len(rows)
    phases: Dict[str, int] = {}
    for r in rows:
        phases[r.get("phase", "?")] = phases.get(r.get("phase", "?"), 0) + 1
    print("[概况] %d 帧 | %.2f s @50Hz | 阶段分布 %s"
          % (n, n / 50.0, ", ".join("%s=%d" % kv for kv in phases.items())))

    # 软起动：kp 轨迹
    kps = [f(r, "kp_leg") for r in rows]
    first_nonzero = next((i for i, v in enumerate(kps) if v > 0.01), None)
    print("[软起动] kp 起点 %.2f → 终点 %.2f" % (kps[0], kps[-1]))
    if first_nonzero is not None:
        print("         首次施加 kp 在第 %d 帧（=%.2f s）" % (first_nonzero + 1, (first_nonzero + 1) / 50.0))
    if kps[-1] < 49.0 and len(phases) > 1:
        print("         ⚠ 结束时 kp 未升满（%.2f），检查 ramp_s（--force-unverified 上限 10.0 属预期）" % kps[-1])

    # 动作饱和
    sat = 0
    max_act = 0.0
    for r in rows:
        for i in range(16):
            v = abs(f(r, "act%d" % i))
            max_act = max(max_act, v)
            if v > 0.95:
                sat += 1
    print("[动作] max|act|=%.2f | 饱和(>0.95) %d 次" % (max_act, sat))

    # 跟踪误差（腿 0..11）
    worst = sorted(
        ((sum(abs(f(r, "tgt_pos%d" % j) - f(r, "pos%d" % j)) for r in rows) / n, j) for j in range(12)),
        reverse=True,
    )
    print("[跟踪] 平均 |目标-实际| 最大的 3 个关节：%s"
          % ", ".join("J%d=%.3f" % (j, e) for e, j in worst[:3]))

    # 力矩 / 温度
    tau_max = max((abs(f(r, "tau%d" % j)) for r in rows for j in range(16)), default=0.0)
    temp_max = max((f(r, "temp%d" % j) for r in rows for j in range(16)), default=0.0)
    print("[力矩] max|tau|=%.1f N·m | [温度] max=%.0f ℃" % (tau_max, temp_max))

    # 姿态
    gz = [f(r, "grav_z") for r in rows]
    print("[姿态] grav_z 范围 [%+.2f, %+.2f]（-1=水平，>-0.3 视为倾倒）"
          % (min(gz), max(gz)))

    # 安全事件
    events = [(r.get("step"), r.get("safety")) for r in rows if r.get("safety")]
    if events:
        print("[安全] %d 次触发，首次在第 %s 帧：%s" % (len(events), events[0][0], events[0][1]))
    else:
        print("[安全] 无触发")


def window(rows: List[Dict[str, str]], at: int, width: int) -> None:
    lo = max(0, at - width)
    hi = min(len(rows), at + width)
    print("\n[窗口] 第 %d~%d 帧" % (lo + 1, hi))
    print("%-5s %-6s %-6s %-8s %-8s %-8s %s"
          % ("step", "phase", "kp", "grav_z", "act0", "tgt0", "pos0"))
    for r in rows[lo:hi]:
        print("%-5s %-6s %-6.1f %-8.3f %-8.3f %-8.3f %-8.3f"
              % (r.get("step"), r.get("phase"), f(r, "kp_leg"), f(r, "grav_z"),
                 f(r, "act0"), f(r, "tgt_pos0"), f(r, "pos0")))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--at", type=int, default=0)
    ap.add_argument("--window", type=int, default=0)
    args = ap.parse_args(argv)

    if not os.path.isfile(args.log):
        print("[错误] 文件不存在: %s" % args.log)
        return 2
    rows = load(args.log)
    summarize(rows)
    if args.window:
        window(rows, args.at, args.window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
