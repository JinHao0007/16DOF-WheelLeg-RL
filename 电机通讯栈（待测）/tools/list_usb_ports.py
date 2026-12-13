# -*- coding: utf-8 -*-
"""列出 USB 串口设备，并给出"绑定物理接口"的建议（Windows / Linux 通用）。

为什么需要它：
    两只 USB-CAN + 一只接收机 USB-TTL 往往是同一颗芯片（CH340/CP210x），
    Linux 下 ttyUSB0/1/2 的分配顺序会随插拔/重启变化；Windows 下 COM 号
    也可能随物理口变化。代码只认"路径"，所以上层不需要改，只要把路径
    固定成稳定别名。

用法：
    python tools\\list_usb_ports.py                 # 列出当前所有串口
    python tools\\list_usb_ports.py --emit-rules    # 额外打印 udev 规则模板

输出示例（Windows）：
    COM        VID:PID     SERIAL      物理位置                      描述
    COM5       1A86:7523   -           USB\\VID_1A86&PID_7523...    USB-SERIAL CH340
建议：把每个物理口对应的 COM 号记下来，固定插口；Linux 用 --emit-rules 生成
      /dev/rc_can_left 之类的固定别名。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")


def _windows() -> list:
    from serial.tools import list_ports

    rows = []
    for info in list_ports.comports():
        rows.append({
            "dev": info.device,
            "hwid": info.hwid or "",
            "serial": info.serial_number or "-",
            "loc": getattr(info, "location", "") or "-",
            "desc": info.description or "",
        })
    return rows


def _posix() -> list:
    base = "/dev/serial/by-path"
    rows = []
    if not os.path.isdir(base):
        return rows
    for name in sorted(os.listdir(base)):
        path = os.path.join(base, name)
        real = os.path.realpath(path)
        rows.append({
            "dev": real,
            "hwid": "",
            "serial": "-",
            "loc": name,
            "desc": os.path.basename(real),
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-rules", action="store_true", help="打印 udev 规则模板")
    args = ap.parse_args()

    rows = _windows() if os.name == "nt" else _posix()
    if not rows:
        print("没有找到串口设备（检查驱动：CH340 / CP210x）")
        return 1

    print("%-10s %-10s %-12s %-46s %s" % ("设备", "VID:PID", "SERIAL", "物理位置", "描述"))
    for r in rows:
        vidpid = ""
        hwid = r["hwid"]
        if "VID_" in hwid and "PID_" in hwid:
            try:
                vid = hwid.split("VID_")[1][:4]
                pid = hwid.split("PID_")[1][:4]
                vidpid = "%s:%s" % (vid, pid)
            except IndexError:
                pass
        print("%-10s %-10s %-12s %-46s %s" % (
            r["dev"], vidpid, r["serial"], r["loc"][:46], r["desc"][:30]))

    print()
    print("固定插口后，把上面每一行记进 04 文档的『设备映射』小节；")
    print("Linux 上用 /dev/serial/by-path/<物理位置> 而不是 /dev/ttyUSB*。")

    if args.emit_rules:
        print()
        print("# /etc/udev/rules.d/99-rc-usb.rules —— 把物理口映射成固定别名")
        print("# 先看 ls -l /dev/serial/by-path/ 得到物理位置，再替换下面的 <PHYS>")
        for alias in ("rc_can_front", "rc_can_rear", "rc_rc_rx"):
            print('SUBSYSTEM=="tty", ENV{ID_PATH}=="<PHYS_%s>", '
                  'SYMLINK+="%s"' % (alias.upper(), alias))
        print("# 例：SUBSYSTEM==\"tty\", ENV{ID_PATH}==\"pci-0000:00:14.0-usb-0:2.1:1.0-port0\", "
              "SYMLINK+=\"rc_can_left\"")
        print("# 生效：sudo udevadm control --reload && sudo udevadm trigger")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
