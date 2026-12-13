# -*- coding: utf-8 -*-
"""检查 04 标定表里的 USB 设备映射是否都在（上电前的 10 秒自检）。

为什么需要：两只 USB-CAN + 一只接收机 USB-TTL 常为同一颗芯片（CH340），
Linux 下 ttyUSB 编号会漂；Windows 下 COM 号也可能换。04 的 devices 段
把它们固定成稳定路径，本工具在开机/上台架前确认"左/右总线都在且没接反"。

用法：
    python tools\\check_ports.py --calib 04_calibration_template.yaml
    python tools\\check_ports.py --calib ..\\04_calibration_template.yaml --allow-loopback

退出码：0 全在；3 有设备缺失（逐条列出）；2 04 里没有 devices 段。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

try:
    import yaml
except ImportError:
    yaml = None

DEFAULT_BITRATE = "1 Mbps"


def _port_exists(spec: str) -> bool:
    """spec 形如 dm:/dev/rc_can_left 或 dm:COM5 或 socketcan:can0 或 loopback。"""
    kind, _, arg = spec.partition(":")
    kind = kind.strip().lower()
    if kind in ("loopback", "lb", ""):
        return True
    if kind in ("socketcan", "sc"):
        return os.path.exists("/sys/class/net/%s" % (arg or "can0"))
    if kind in ("dm", "dm_serial", "serial"):
        path = arg.strip()
        if path.startswith("/dev/"):
            return os.path.exists(path)
        if os.name == "nt":
            from serial.tools import list_ports
            want = path.upper()
            return any(p.device.upper() == want for p in list_ports.comports())
        return os.path.exists(path)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True, help="04 标定表路径")
    ap.add_argument("--allow-loopback", action="store_true", help="允许 loopback 设备（台架模拟）")
    args = ap.parse_args()

    if yaml is None:
        print("需要 PyYAML")
        return 2
    try:
        doc = yaml.safe_load(open(args.calib, encoding="utf-8")) or {}
    except OSError as exc:
        print("读不到 %s：%s" % (args.calib, exc))
        return 2

    devices = doc.get("devices") or {}
    if not devices:
        print("04 里没有 devices 段（见 24_usb_device_binding.md）。")
        return 2

    missing = []
    print("设备映射检查（%s）" % args.calib)
    print("%-12s %-34s %s" % ("用途", "配置路径", "状态"))
    for role, spec in devices.items():
        ok = _port_exists(str(spec))
        if not ok and args.allow_loopback and str(spec).startswith("loopback"):
            ok = True
        print("%-12s %-34s %s" % (role, str(spec), "OK" if ok else "缺失"))
        if not ok:
            missing.append((role, str(spec)))

    if missing:
        print()
        print("缺失 %d 项——先执行：python tools\\list_usb_ports.py --emit-rules" % len(missing))
        return 3
    print()
    print("全部就绪。下一步：probe_id 逐路核对 ID 集合（防左右接反）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
