"""RS03 台架命令行：scan / info / get / set / zero / mit / bench / fault。

台架上不用写 Python，直接：

    python rs03_cli.py --transport dm:COM3 scan
    python rs03_cli.py --transport dm:COM3 --id 1 info
    python rs03_cli.py --transport dm:COM3 --id 1 mit --pos 0.1 --kp 5 --kd 1 --enable --duration 2

传输描述：
    dm:COM3            达妙 USB-CAN（默认 1 Mbps）
    socketcan:can0     Linux / Jetson 原生 CAN
    loopback           自带假电机（不需要硬件，用来验证命令本身）
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from typing import List, Optional

from rs03_driver import RS03Driver, RS03Error, make_transport
from rs03_frame import MODELS, Param


# ------------------------------------------------------------------ 回环假电机
class _FakeThread:
    """在后台持续 pump 假电机；只有 --transport loopback 时启动。"""

    def __init__(self, peer, bus) -> None:
        self.peer = peer
        self.bus = bus
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.bus.pump()
            time.sleep(0.001)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1.0)


def _open(args):
    """返回 (transport, 清理器)。loopback 时清理器负责关假电机线程。"""
    if args.transport == "loopback":
        from fake_motors_v2 import ParamFakeBus
        from rs03_frame import MODELS
        from transport.loopback import make_pair

        apps, peer = make_pair()
        ids = list(range(1, 17))
        bus = ParamFakeBus(peer, ids, [MODELS[args.model]] * len(ids))
        th = _FakeThread(peer, bus).__enter__()
        apps.open()
        peer.open()
        return apps, th
    tr = make_transport(args.transport)
    tr.open()
    return tr, None


def _close(tr, cleaner) -> None:
    try:
        tr.close()
    finally:
        if cleaner is not None:
            cleaner.__exit__()


def _fmt_param(index: int, pv) -> str:
    raw = pv.raw
    if len(raw) >= 4:
        import struct

        f = struct.unpack("<f", raw[:4])[0]
        u = struct.unpack("<I", raw[:4])[0]
        return "0x%04X = u8:%3d u32:%-10d f32:%+.4f  raw=%s" % (
            index,
            raw[0],
            u,
            f,
            raw.hex(),
        )
    return "0x%04X = %s" % (index, raw.hex())


# ------------------------------------------------------------------ 子命令
def cmd_scan(args) -> int:
    tr, cleaner = _open(args)
    try:
        lo, hi = args.ids
        found: List[int] = []
        for mid in range(lo, hi + 1):
            drv = RS03Driver(tr, mid, limits=MODELS[args.model], timeout=args.timeout, retries=1)
            t0 = time.monotonic()
            try:
                drv.read_param(Param.MECH_POS)
                dt_ms = (time.monotonic() - t0) * 1000
                found.append(mid)
                print("  [在线] 电机 %2d 在线  应答 %.1f ms" % (mid, dt_ms))
            except RS03Error:
                print("  [   ] 电机 %2d 无应答" % mid)
        print("\n共 %d 台在线：%s" % (len(found), found))
        return 0 if found else 2
    finally:
        _close(tr, cleaner)


def cmd_info(args) -> int:
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        print("电机 %d" % args.id)
        try:
            v = drv.read_version()
            print("  固件版本     0x%08X" % v)
        except RS03Error as exc:
            print("  固件版本     读不到（%s）" % exc)
        for name, index in [
            ("运行模式", Param.RUN_MODE),
            ("力矩上限", Param.LIMIT_TORQUE),
            ("速度上限", Param.LIMIT_SPEED),
            ("电流上限", Param.LIMIT_CURRENT),
            ("CAN 超时", Param.CAN_TIMEOUT),
            ("零位标志", Param.ZERO_STA),
            ("母线电压", Param.VBUS),
        ]:
            try:
                print("  %-10s %s" % (name, _fmt_param(index, drv.read_param(index))))
            except RS03Error as exc:
                print("  %-10s 读不到（%s）" % (name, exc))
        return 0
    finally:
        _close(tr, cleaner)


def cmd_get(args) -> int:
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        pv = drv.read_param(args.index)
        if args.type == "f32":
            print("%.6f" % pv.as_f32())
        elif args.type == "u32":
            print(pv.as_u32())
        elif args.type == "u8":
            print(pv.as_u8())
        else:
            print(_fmt_param(args.index, pv))
        return 0
    finally:
        _close(tr, cleaner)


def cmd_set(args) -> int:
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        if args.type == "f32":
            drv.write_param_f32(args.index, float(args.value))
        elif args.type == "u32":
            drv.write_param_u32(args.index, int(args.value, 0))
        else:
            drv.write_param_u8(args.index, int(args.value, 0))
        print("已写 0x%04X = %s（已回读确认）" % (args.index, args.value))
        if args.save:
            drv.save_param()
            print("已发保存命令（Type 22）")
        return 0
    finally:
        _close(tr, cleaner)


def cmd_zero(args) -> int:
    if not args.yes:
        print("设置零位会改变电机坐标系，真机上请先确认整机已顶在标定姿态。加 --yes 执行。")
        return 3
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        drv.set_zero()
        time.sleep(0.2)
        print("电机 %d 已发设零（Type 6），当前位置 = %.4f rad" %
              (args.id, drv.read_feedback().pos))
        return 0
    finally:
        _close(tr, cleaner)


def cmd_mit(args) -> int:
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        if args.enable:
            drv.enable()
            time.sleep(0.1)
        t0 = time.monotonic()
        n = 0
        while time.monotonic() - t0 < args.duration:
            y = args.pos + args.amp * math.sin(2 * math.pi * args.freq * (time.monotonic() - t0))
            drv.write_mit(y, 0.0, kp=args.kp, kd=args.kd, torque=args.torque)
            n += 1
            time.sleep(1.0 / args.rate)
        drv.stop()
        print("发送 %d 帧（%.1f Hz），已停止" % (n, n / max(1e-6, args.duration)))
        return 0
    finally:
        _close(tr, cleaner)


def cmd_bench(args) -> int:
    """S2/S3 的最小版：使能 → 小幅正弦 → 统计回帧率与延迟 → 停止。"""
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        drv.enable()
        time.sleep(0.1)
        t0 = time.monotonic()
        sent = 0
        got = 0
        while time.monotonic() - t0 < args.duration:
            y = args.amp * math.sin(2 * math.pi * args.freq * (time.monotonic() - t0))
            t1 = time.monotonic()
            drv.write_mit(y, 0.0, kp=args.kp, kd=args.kd)
            sent += 1
            try:
                drv.read_feedback(timeout=0.02)
                got += 1
                print("  pos=%+.4f  .  %.1f ms" % (y, (time.monotonic() - t1) * 1000), end="\r")
            except RS03Error:
                pass
            time.sleep(1.0 / args.rate)
        drv.stop()
        total = time.monotonic() - t0
        print("\n发送 %d 帧，收到 %d 帧（%.1f%%），时长 %.1f s" % (
            sent, got, 100.0 * got / max(1, sent), total))
        return 0 if got >= sent * 0.9 else 4
    finally:
        _close(tr, cleaner)


def cmd_fault(args) -> int:
    tr, cleaner = _open(args)
    try:
        drv = RS03Driver(tr, args.id, limits=MODELS[args.model], timeout=args.timeout)
        f = drv.read_fault()
        print("无故障帧" if f is None else "故障：mode=%d type=%d fault=0x%08X warn=0x%08X" % (
            f.mode, f.fault_type, f.fault_bits, f.warning_bits))
        return 0
    finally:
        _close(tr, cleaner)


# ------------------------------------------------------------------ 入口
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RS03 台架命令行")
    p.add_argument("--transport", default="dm:COM3", help="dm:COM3 / socketcan:can0 / loopback")
    p.add_argument("--id", type=int, default=1, help="电机 ID（默认 1）")
    p.add_argument("--timeout", type=float, default=0.05, help="等应答超时（秒）")
    p.add_argument("--model", default="rs-03", choices=["rs-03", "rs-02"], help="电机型号（五量程）")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="扫描在线电机")
    s.add_argument("--ids", type=int, nargs=2, default=(1, 16), metavar=("LO", "HI"))
    s.set_defaults(func=cmd_scan)

    s = sub.add_parser("info", help="读版本与关键参数")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("get", help="读一个参数")
    s.add_argument("index", type=lambda x: int(x, 0))
    s.add_argument("--type", choices=["auto", "u8", "u32", "f32"], default="auto")
    s.set_defaults(func=cmd_get)

    s = sub.add_parser("set", help="写一个参数（默认回读确认）")
    s.add_argument("index", type=lambda x: int(x, 0))
    s.add_argument("value")
    s.add_argument("--type", choices=["u8", "u32", "f32"], default="f32")
    s.add_argument("--save", action="store_true", help="写后保存到 Flash")
    s.set_defaults(func=cmd_set)

    s = sub.add_parser("zero", help="设置机械零位（危险，需 --yes）")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_zero)

    s = sub.add_parser("mit", help="持续发 MIT 帧（可带正弦）")
    s.add_argument("--pos", type=float, default=0.0)
    s.add_argument("--amp", type=float, default=0.0)
    s.add_argument("--freq", type=float, default=0.5)
    s.add_argument("--kp", type=float, default=0.0)
    s.add_argument("--kd", type=float, default=0.0)
    s.add_argument("--torque", type=float, default=0.0)
    s.add_argument("--rate", type=float, default=50.0)
    s.add_argument("--duration", type=float, default=2.0)
    s.add_argument("--enable", action="store_true")
    s.set_defaults(func=cmd_mit)

    s = sub.add_parser("bench", help="使能+正弦+回帧率统计")
    s.add_argument("--amp", type=float, default=0.1)
    s.add_argument("--freq", type=float, default=0.5)
    s.add_argument("--kp", type=float, default=5.0)
    s.add_argument("--kd", type=float, default=1.0)
    s.add_argument("--rate", type=float, default=50.0)
    s.add_argument("--duration", type=float, default=2.0)
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("fault", help="读故障帧")
    s.set_defaults(func=cmd_fault)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except RS03Error as exc:
        print("错误：%s" % exc, file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
