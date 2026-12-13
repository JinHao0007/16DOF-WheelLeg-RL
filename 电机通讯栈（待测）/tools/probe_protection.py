"""写入电机侧限幅并**回读验证**（台架/单电机）。

为什么需要它：`apply_protection()` 只返回"成功发出几帧"，
不证明电机真的接受了参数——固件拒绝、参数只读、ID 写错都会静默。
本工具按"写 → 读 → 比对"三步，把每一项打成通过/失败。

用法（单电机，先断开整机）：
    python tools\\probe_protection.py --bus dm:COM3 --id 1 --model rs-03 `
        --torque 20 --speed 12 --timeout-ms 500

    python tools\\probe_protection.py --bus loopback --id 1 --model rs-03 --dry-run

判据：
  - 回读值与写入值同量级（f32 允许 1e-3 相对误差）；
  - 0x7028 回读 tick 数 == ms*20；
  - 回读失败（超时）也判失败——说明这台电机不支持读参数或帧格式不对。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "can_io" / "python"))
sys.path.insert(0, str(ROOT / "rl_deploy"))

import rs03_frame as rf  # noqa: E402
from hardware import MotorBus  # noqa: E402


def _rel_close(a: float, b: float, tol: float = 1e-3) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= tol * max(1.0, abs(b))


def main() -> int:
    ap = argparse.ArgumentParser(description="写限幅并回读验证")
    ap.add_argument("--bus", required=True, help="dm:COM3 / socketcan:can0 / loopback")
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--model", choices=["rs-03", "rs-02"], default="rs-03")
    ap.add_argument("--torque", type=float, default=None, help="0x700B 力矩上限 N·m")
    ap.add_argument("--speed", type=float, default=None, help="0x7017 速度上限 rad/s")
    ap.add_argument("--timeout-ms", type=int, default=None, help="0x7028 超时 ms（0=禁用）")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要写入的值，不打开总线")
    args = ap.parse_args()

    cap = {"rs-03": 60.0, "rs-02": 17.0}[args.model]
    plan = []
    if args.torque is not None:
        if args.torque <= 0 or args.torque > cap:
            print("[输入] torque=%.1f 超出 %s 额定 (0, %.0f]" % (args.torque, args.model, cap))
            return 2
        plan.append(("力矩上限 0x700B", args.torque, rf.Param.LIMIT_TORQUE))
    if args.speed is not None:
        if args.speed <= 0:
            print("[输入] speed 必须 > 0")
            return 2
        plan.append(("速度上限 0x7017", args.speed, rf.Param.LIMIT_SPEED))
    if args.timeout_ms is not None:
        if args.timeout_ms < 0:
            print("[输入] timeout 必须 >= 0")
            return 2
        plan.append(("CAN 超时 0x7028(ms)", args.timeout_ms, rf.Param.CAN_TIMEOUT))
    if not plan:
        print("没有要写的参数（给 --torque/--speed/--timeout-ms 至少一个）")
        return 2

    for name, val, idx in plan:
        print("[计划] %-22s = %-8s (0x%04X)" % (name, val, idx))
    if args.dry_run:
        return 0
    if args.bus.startswith("loopback"):
        print("[总线] loopback 不验证回读（假电机恒应答写入值）")
        return 0

    # P1（第 3 轮）：MotorBus 要求 16 个 id，单电机探针必须走 RS03Driver
    from rs03_driver import RS03Driver
    from transport import open_transport

    from rs03_driver import RS03Error, RS03Timeout

    drv = None
    try:
        transport = open_transport(args.bus)
        drv = RS03Driver(transport, args.id, owns_transport=True)
        drv.open()
        if args.torque is not None:
            drv.write_param_f32(rf.Param.LIMIT_TORQUE, float(args.torque), verify=False)
        if args.speed is not None:
            drv.write_param_f32(rf.Param.LIMIT_SPEED, float(args.speed), verify=False)
        if args.timeout_ms is not None:
            drv.write_param_u32(rf.Param.CAN_TIMEOUT, int(args.timeout_ms) * 20, verify=False)
        fails = 0
        if args.torque is not None:
            got = drv.read_param_f32(rf.Param.LIMIT_TORQUE)
            ok = _rel_close(got, args.torque)
            print("[回读] 力矩上限 = %.3f（写 %.3f）%s" % (got, args.torque, "OK" if ok else "FAIL"))
            fails += 0 if ok else 1
        if args.speed is not None:
            got = drv.read_param_f32(rf.Param.LIMIT_SPEED)
            ok = _rel_close(got, args.speed)
            print("[回读] 速度上限 = %.3f（写 %.3f）%s" % (got, args.speed, "OK" if ok else "FAIL"))
            fails += 0 if ok else 1
        if args.timeout_ms is not None:
            got = drv.read_param_u32(rf.Param.CAN_TIMEOUT)
            want = int(args.timeout_ms) * 20
            ok = got == want
            print("[回读] 超时 = %d tick（写 %d tick = %d ms）%s"
                  % (got, want, args.timeout_ms, "OK" if ok else "FAIL"))
            fails += 0 if ok else 1
        return 0 if fails == 0 else 3
    except RS03Timeout as exc:
        print("[超时] %s（检查 1 Mbps / ID / 接线）" % exc)
        return 3
    except Exception as exc:
        print("[错误] %s" % exc)
        return 3
    finally:
        if drv is not None:
            try:
                drv.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
