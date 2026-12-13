"""③ 标零位：把关节摆到机械零位，把它登记成电机 0 点。

用法：
    python probe_zero.py --bus socketcan:can0 --ids 1-16 --dry-run   # 只读，不改
    python probe_zero.py --bus socketcan:can0 --ids 1-16 --yes       # 真写
    python probe_zero.py --bus loopback --fake 1,2 --yes             # 无硬件自测

流程（逐台）：
    1. 读当前位置，打印；
    2. 提示"手工把该关节摆到零位，回车继续"（--yes 时跳过确认）；
    3. 发 Type 6 SET_ZERO_POSITION；
    4. 300 ms 后回读，位置应 ≈ 0（|pos| < 0.01 rad 判通过）；
    5. 结果写 zero_report.yaml。

安全：
  * 标零不可撤销（要恢复得再标一次），所以默认要求交互确认；
  * 位置超过 ±0.35 rad 会额外警告——多半是关节没摆到位；
  * Type 6 不写 Flash；要不要持久化，用 --save 追加 Type 22。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from _probe_common import fmt_fb, install_stop_handler, open_bench, parse_ids

ZERO_TOL = 0.01  # rad
WARN_POS = 0.35  # rad


def zero_one(bench, motor_id: int, assume_yes: bool, save: bool) -> dict:
    rec = {"id": motor_id, "before": None, "after": None, "ok": False, "note": ""}

    fb = bench.wait_feedback(motor_id, timeout_ms=300)
    if fb is None:
        rec["note"] = "无反馈"
        return rec
    rec["before"] = fb.pos
    print("  ID %-3d 当前 %s" % (motor_id, fmt_fb(fb)))
    if abs(fb.pos) > WARN_POS:
        print("         ⚠ 当前位置偏离 0 达 %.3f rad，确认这是零位吗？" % fb.pos)

    if not assume_yes:
        ans = input("         确认此位置为该关节零位？输入 y 继续，其他跳过：").strip().lower()
        if ans != "y":
            rec["note"] = "用户跳过"
            return rec

    # 标零前先使能：部分固件在失能状态下拒绝 SET_ZERO（象限 III-7）。
    # 使能但 kp=kd=0，关节不会被推走。
    bench.enable(motor_id)
    bench.pump(0.1)

    if not bench.set_zero(motor_id):
        rec["note"] = "发送失败"
        return rec
    bench.pump(0.3)
    if save:
        from rs03_frame import encode_save_param

        bench.send(encode_save_param(motor_id, 1))
        bench.pump(0.15)

    fb2 = bench.wait_feedback(motor_id, timeout_ms=300)
    bench.stop(motor_id)
    rec["after"] = fb2.pos if fb2 else None
    rec["ok"] = fb2 is not None and abs(fb2.pos) < ZERO_TOL
    if not rec["ok"]:
        rec["note"] = "回读未归零" if fb2 else "回读无反馈"
    print("         标定后 %s  %s" % (fmt_fb(fb2), "OK" if rec["ok"] else "✗ " + rec["note"]))
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description="RS03 零位标定")
    parser.add_argument("--bus", required=True)
    parser.add_argument("--ids", default="1-16")
    parser.add_argument("--yes", action="store_true", help="不交互，直接标（危险）")
    parser.add_argument("--dry-run", action="store_true", help="只读位置，不写零位")
    parser.add_argument("--save", action="store_true", help="标完追加 Type 22 写 Flash")
    parser.add_argument("--fake", default="1,2")
    parser.add_argument("--model", default="rs-03", choices=["rs-03", "rs-02"], help="电机型号（决定五量程）")
    parser.add_argument("--report", default=os.path.join(os.path.dirname(__file__), "zero_report.yaml"))
    args = parser.parse_args()

    ids = parse_ids(args.ids)
    fake = parse_ids(args.fake) if args.bus.startswith("loopback") else None
    from rs03_frame import MODELS
    bench = open_bench(args.bus, fake_ids=fake, limits=MODELS[args.model])
    install_stop_handler(bench, ids)
    print("=" * 70)
    print("RS03 零位标定   总线=%s   %s" % (
        bench.bus.description, "只读(dry-run)" if args.dry_run else "写入"))
    print("=" * 70)

    results = []
    try:
        for mid in ids:
            if args.dry_run:
                fb = bench.wait_feedback(mid, timeout_ms=300)
                if fb is None:
                    print("  ID %-3d 无反馈" % mid)
                    continue
                print("  ID %-3d %s" % (mid, fmt_fb(fb)))
                results.append({"id": mid, "before": fb.pos, "after": fb.pos,
                                "ok": False, "note": "dry-run"})
            else:
                results.append(zero_one(bench, mid, args.yes, args.save))
    except KeyboardInterrupt:
        print("\n中断。")
    finally:
        bench.close()

    ok = [r for r in results if r["ok"]]
    print("\n完成：%d 台已归零 / %d 台参与" % (len(ok), len(results)))
    if not args.dry_run and results:
        try:
            with open(args.report, "w", encoding="utf-8") as f:
                f.write("# 零位标定报告（probe_zero.py 自动生成）\n")
                f.write("# 把这些值填回 calibration.yaml 时，若电机已标零，zero_offset 记 0\n")
                f.write("零位标定:\n")
                for r in results:
                    f.write("  - id: %d          # 与 04 标定表同名（can_id 为兼容别名）\n    can_id: %d\n    before: %s\n    after: %s\n    ok: %s\n%s" % (
                        r["id"], r["id"],
                        "null" if r["before"] is None else "%.4f" % r["before"],
                        "null" if r["after"] is None else "%.4f" % r["after"],
                        "true" if r["ok"] else "false",
                        ("    note: %s\n" % r["note"]) if r["note"] else "",
                    ))
            print("报告已写入：%s" % args.report)
        except OSError as exc:
            print("写报告失败：%s" % exc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
