"""② 测方向：给一个正角目标，电机到底往哪边转？

用法：
    python probe_direction.py --bus socketcan:can0 --ids 1-16
    python probe_direction.py --bus dm:/dev/ttyACM0 --ids 1-16 --step 0.08
    python probe_direction.py --bus loopback --fake 1,2        # 无硬件自测

原理：读一次位置 p0 → 发 MIT(pos=p0+step, kp=5, kd=1) 保持 0.4 s
      → 再读 p1，delta = p1 - p0。delta > 0 说明"正角目标 = 正方向反馈"，
      即 direction = +1；反之 -1。

注意：
  * step 默认 0.1 rad，脚本硬上限 0.15 rad、Kp 上限 10——不会伤机械；
  * 测的是"编码器符号"，与装配无关；真正的 direction 要结合关节定义填；
  * 测完自动 stop()，不会一直出力。
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from _probe_common import (
    MAX_STEP,
    clamp_step,
    fmt_fb,
    install_stop_handler,
    open_bench,
    parse_ids,
    yaml_motor_patch,
)

TOL = 0.02  # rad，小于它认为"没动"


def measure_one(bench, motor_id: int, step: float, kp: float, kd: float,
                hold_ms: int) -> dict:
    out = {"id": motor_id, "ok": False, "sign": 0, "p0": 0.0, "p1": 0.0, "note": ""}

    fb0 = bench.wait_feedback(motor_id, timeout_ms=300)
    if fb0 is None:
        out["note"] = "无反馈（不在线 / ID 不对）"
        return out

    bench.enable(motor_id)
    bench.pump(0.1)

    p0 = fb0.pos
    target = p0 + clamp_step(step)
    bench.hold(motor_id, target, kp, kd, hold_ms / 1000.0)
    fb1 = bench.last(motor_id)
    p1 = fb1.pos if fb1 is not None else p0

    # 回中后停：先软回原位置，再 stop，避免放开瞬间甩动
    bench.hold(motor_id, p0, kp * 0.5, kd, 0.25)
    bench.stop(motor_id)

    delta = p1 - p0
    out.update(ok=True, p0=p0, p1=p1)
    if delta > TOL:
        out["sign"] = 1
    elif delta < -TOL:
        out["sign"] = -1
    else:
        out["note"] = "几乎没动（didn't move）"

    if abs(delta) > 3.0 * abs(step) + 0.05:
        out["note"] = (out["note"] + " 位移异常大(%.3f)，查限位/量程" % delta).strip()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="测 RS03 的反馈方向符号")
    parser.add_argument("--bus", required=True, help="socketcan:can0 / dm:COM3 / loopback")
    parser.add_argument("--ids", default="1-16")
    parser.add_argument("--step", type=float, default=0.1, help="目标角步长 rad（≤0.15）")
    parser.add_argument("--kp", type=float, default=5.0, help="测试增益（≤10）")
    parser.add_argument("--kd", type=float, default=1.0)
    parser.add_argument("--hold-ms", type=int, default=400)
    parser.add_argument("--fake", default="1,2,3")
    parser.add_argument("--model", default="rs-03", choices=["rs-03", "rs-02"], help="电机型号（决定五量程）")
    parser.add_argument("--bus-name", default="can0", help="写进标定表的 bus 字段（can0/can1）")
    parser.add_argument(
        "--joints",
        default="",
        help="可选：按 --ids 顺序给 16 个关节名，如 FL.hip,FL.thigh,FL.calf,FR.hip,...",
    )
    parser.add_argument("--out", default="", help="可选：把结果写成 calibration 片段文件")
    args = parser.parse_args()

    if args.step > MAX_STEP:
        print("step 上限 %.2f rad，已自动收敛。" % MAX_STEP)
        args.step = MAX_STEP

    ids = parse_ids(args.ids)
    fake = parse_ids(args.fake) if args.bus.startswith("loopback") else None
    joint_names = [x.strip() for x in args.joints.split(",") if x.strip()] if args.joints else []
    if joint_names and len(joint_names) != len(ids):
        print("--joints 给了 %d 个名字，但 --ids 是 %d 台，名字按 ID 顺序对齐后忽略多余项。"
              % (len(joint_names), len(ids)))
    from rs03_frame import MODELS
    bench = open_bench(args.bus, fake_ids=fake, limits=MODELS[args.model])
    install_stop_handler(bench, ids)
    print("=" * 78)
    print("RS03 方向测量   总线=%s   step=%.2f rad   Kp=%.1f   Kd=%.1f"
          % (bench.bus.description, args.step, args.kp, args.kd))
    print("=" * 78)
    print("  %-4s %-22s %-22s %-8s %s" % ("ID", "零位 p0", "给正目标后 p1", "方向", "备注"))
    print("  " + "-" * 74)

    results = []
    try:
        for mid in ids:
            r = measure_one(bench, mid, args.step, args.kp, args.kd, args.hold_ms)
            results.append(r)
            if not r["ok"]:
                print("  %-4d %-22s %-22s %-8s %s" % (mid, "-", "-", "-", r["note"]))
                continue
            print("  %-4d %-22s %-22s %-8s %s" % (
                mid,
                "%+.3f rad" % r["p0"],
                "%+.3f rad (Δ%+.3f)" % (r["p1"], r["p1"] - r["p0"]),
                "%+d" % r["sign"] if r["sign"] else "?",
                r["note"],
            ))
    except KeyboardInterrupt:
        print("\n中断，正在停止所有已测电机...")
        for mid in ids:
            bench.stop(mid)
    finally:
        bench.close()

    good = [r for r in results if r["ok"] and r["sign"]]
    print("\n" + "=" * 78)
    print("测得 %d 台有方向，%d 台无响应/未动" % (len(good), len(results) - len(good)))
    if good and not joint_names:
        print("\n未给 --joints，不生成可粘贴片段：joint 名不能猜，写空字符串会污染标定表。")
        print("请重跑并加 --joints FR.hip,FR.thigh,...（顺序与 --ids 一致）")
    if good and joint_names:
        print("\n可直接粘进 calibration.yaml 的 motors 段（verified 先留 false，装完再核）：")
        # 名字按 --ids 顺序对齐；结果按 id 回查，不能按 good 的下标取（drop 失败台会错位）
        name_by_id = {mid: joint_names[i] for i, mid in enumerate(ids) if i < len(joint_names)}
        rows = []
        for r in good:
            jn = name_by_id.get(r["id"], "")
            if not jn:
                raise SystemExit("内部错误：id=%d 没有关节名" % r["id"])
            rows.append(
                {
                    "joint": jn,
                    "bus": args.bus_name,
                    "id": r["id"],
                    "dir": r["sign"],
                    "zero_offset": 0.0,
                    "is_wheel": jn.lower().endswith("wheel"),
                    "model": args.model,
                }
            )
        patch = yaml_motor_patch(rows, model=args.model)
        for line in patch:
            print(line)
        if args.out:
            try:
                with open(args.out, "w", encoding="utf-8") as f:
                    f.write("# probe_direction.py 自动生成，粘进 calibration.yaml 的 motors 段\n")
                    f.write("motors:\n")
                    f.write("\n".join(patch) + "\n")
                print("\n片段已写入：%s" % args.out)
            except OSError as exc:
                print("\n写文件失败：%s" % exc)
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
