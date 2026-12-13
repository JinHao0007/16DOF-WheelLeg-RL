"""① 扫 ID：这条总线上到底挂了哪些电机？

用法：
    python probe_id.py --bus socketcan:can0 --ids 1-32
    python probe_id.py --bus dm:/dev/ttyACM0 --ids 1-16
    python probe_id.py --bus loopback --fake 1,5,9        # 无硬件自测

判据：RS03 是"收到帧才回帧"，所以对每个候选 ID 发一帧
      零力矩 MIT（kp=0, kd=0, tau=0，电机不会动），
      200 ms 内收到 Type 2 反馈 → 该 ID 在线。

输出：ID / 反馈数 / 位置 / 温度 / 结论。可直接填 calibration.yaml 的
      motors[i].can_id（记得同时记 bus）。
"""

from __future__ import annotations

import argparse
import sys
import time

from _probe_common import Bench, fmt_fb, open_bench, parse_ids


def passive_listen(bench: Bench, ms: int) -> dict:
    """只听不发：看总线上有没有别的程序在发命令（能看到它的反馈）。"""
    print("\n[A] 被动监听 %.1f s（不发任何帧）..." % (ms / 1000.0))
    seen = {}
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        bench.pump(0.05)
        for mid in list(bench._seq):
            seen[mid] = bench._seq[mid]
    if seen:
        print("    听到 %d 台：%s" % (len(seen), ", ".join(str(k) for k in sorted(seen))))
    else:
        print("    安静（没有别的程序在发命令）")
    return seen


def probe_id(bench: Bench, motor_id: int, timeout_ms: int) -> int:
    """对单个 ID 发零力矩帧，返回收到的反馈帧数。"""
    start = bench.seq(motor_id)
    end = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < end:
        bench.mit(motor_id, 0.0, kp=0.0, kd=0.0, tau=0.0)
        bench.pump(0.02)
    return bench.seq(motor_id) - start


def main() -> int:
    parser = argparse.ArgumentParser(description="扫描 CAN 总线上的 RS03 电机 ID")
    parser.add_argument("--bus", required=True, help="socketcan:can0 / dm:COM3 / loopback")
    parser.add_argument("--ids", default="1-16", help="候选 ID，如 1-32 或 1,3,5")
    parser.add_argument("--timeout-ms", type=int, default=200, help="单台等待时间")
    parser.add_argument("--listen-ms", type=int, default=1500, help="被动监听时长，0=跳过")
    parser.add_argument("--fake", default="1,5,9", help="loopback 模式下模拟的 ID")
    parser.add_argument("--model", default="rs-03", choices=["rs-03", "rs-02"], help="电机型号（决定五量程）")
    args = parser.parse_args()

    ids = parse_ids(args.ids)
    fake = parse_ids(args.fake) if args.bus.startswith("loopback") else None
    from rs03_frame import MODELS
    bench = open_bench(args.bus, fake_ids=fake, limits=MODELS[args.model])
    print("=" * 66)
    print("RS03 ID 扫描   总线=%s   候选=%d 个" % (bench.bus.description, len(ids)))
    print("=" * 66)

    try:
        if args.listen_ms > 0:
            passive_listen(bench, args.listen_ms)

        print("\n[B] 逐 ID 点名（零力矩帧，不会动）...")
        print("  %-4s %-7s %-30s %s" % ("ID", "反馈数", "最新反馈", "结论"))
        print("  " + "-" * 62)
        online = []
        for mid in ids:
            n = probe_id(bench, mid, args.timeout_ms)
            fb = bench.last(mid)
            ok = n > 0
            if ok:
                online.append(mid)
            print("  %-4d %-7d %-30s %s"
                  % (mid, n, fmt_fb(fb), "在线" if ok else "无响应"))

        print("\n" + "=" * 66)
        if online:
            print("在线 %d 台：%s" % (len(online), ", ".join(str(i) for i in online)))
            print("提示：若数量与装配不符，检查电机供电、总线终端电阻、波特率(应 1M)。")
        else:
            print("一台都没扫到。排查顺序：")
            print("  1) 电机上电了吗？指示灯状态？")
            print("  2) 波特率是不是 1 Mbps（RS03 出厂默认 1M）？")
            print("  3) 适配器驱动 / 接口是否起来（ip link show can0）？")
            print("  4) 总线两端各 120Ω 终端电阻装了吗？")
            print("  5) 电机 ID 是否被改成别的段（试试 --ids 1-64）？")
        print("=" * 66)
        return 0 if online else 1
    finally:
        bench.close()


if __name__ == "__main__":
    sys.exit(main())
