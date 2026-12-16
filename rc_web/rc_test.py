#!/usr/bin/env python3
"""SBUS 遥控器测试工具（只读，不碰电机）。

用法（在狗上执行）：
    python3 rc_console/rc_test.py                  # 自动找串口，测 3 秒
    python3 rc_console/rc_test.py --port /dev/ttyUSB0
    python3 rc_console/rc_test.py --raw            # 只打印原始字节，排查反相/波特率
    python3 rc_console/rc_test.py --seconds 10

它只做三件事：
    1. 自动找 /dev/ttyACM* /dev/ttyUSB*（或用 --port 指定）
    2. 按 100000 8E2 打开串口，用 rc_sbus 解 SBUS 帧
    3. 打印：有没有帧、16 通道原始值、归一化值、开关、映射后的 vx/vy/yaw/急停

什么时候看到什么：
    * 一直"没收到任何数据" → 串口没接对 / 接收机没通电 / 没对码
    * 收到字节但"没解析出帧" → 多半是 SBUS 反相信号直连 USB-TTL（需要反相器），
      或者波特率不对；用 --raw 看原始字节确认
    * 帧正常、通道值会随摇杆变 → 遥控器这条链路就通了
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import serial  # pyserial
except ImportError:
    print("缺少 pyserial：pip install pyserial（或 sudo apt install python3-serial）")
    raise SystemExit(1)

from rc_sbus import SbusRemote, SWITCH_HIGH, SWITCH_LOW, SWITCH_MID  # noqa: E402
from rc_map import CommandMapper  # noqa: E402

SW_CN = {SWITCH_LOW: "低", SWITCH_MID: "中", SWITCH_HIGH: "高"}


def guess_port() -> str:
    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]
    print("发现多个串口：")
    for i, p in enumerate(candidates):
        print("  [%d] %s" % (i, p))
    return candidates[0]


def run_raw(port: str, baud: int, seconds: float) -> int:
    """只看原始字节：判断串口有没有数据、是不是反相/波特率不对。"""
    try:
        ser = serial.Serial(port, baud, timeout=0.2,
                            bytesize=serial.EIGHTBITS,
                            parity=serial.PARITY_EVEN,
                            stopbits=serial.STOPBITS_TWO)
    except Exception as exc:  # noqa: BLE001
        print("打开串口 %s 失败：%s" % (port, exc))
        return 1

    print("--raw 模式：串口 %s，波特率 %d，读 %.1f 秒，只打印原始字节" % (port, baud, seconds))
    print("正常 SBUS 帧：每 25 字节开头是 0F（十六进制）。如果收到一堆乱码字节但没有 0f，")
    print("多半是：反相信号直连（需要反相器）/ 波特率不对 / 线接错。")
    t0 = time.time()
    total = 0
    buf = bytearray()
    while time.time() - t0 < seconds:
        data = ser.read(64)
        if data:
            total += len(data)
            buf.extend(data)
            print("  +%3d 字节  %s" % (len(data), data[:32].hex(" ")))
    ser.close()
    print("总共收到 %d 字节；其中 0x0F 出现 %d 次" % (total, buf.count(0x0F)))
    if total == 0:
        print("→ 一个字节都没收到：串口选错 / 接收机没通电 / 线没接到接收机的信号脚 / 共地没接")
    elif buf.count(0x0F) == 0:
        print("→ 有字节但没有 0x0F 帧头：重点怀疑 SBUS 反相问题，或波特率不是 100000")
    return 0


def run_normal(port: str, baud: int, seconds: float) -> int:
    remote = SbusRemote(port=port, baudrate=baud, timeout=0.02)
    if not remote.open():
        print("打开串口失败：%s" % remote.state.error)
        return 1
    mapper = CommandMapper()

    print("开始测试：串口 %s，波特率 %d，测 %.1f 秒……" % (port, baud, seconds))
    print("请依次做：① 什么都不动（看中位是不是 0）② 前后推 CH2 ③ 左右推 CH4")
    print("④ 左右推 CH1 ⑤ 拨急停开关（CH7）")
    print("")

    t0 = time.time()
    last_print = 0.0
    last_state = None
    seen_estop = False
    cmd = None
    while time.time() - t0 < seconds:
        st = remote.poll()
        last_state = st
        if st.connected:
            cmd = mapper.map(st.axes, st.switches)
            if cmd.estop:
                seen_estop = True
        now = time.time()
        if now - last_print >= 0.5:
            last_print = now
            if not st.connected:
                print("[%.1fs] 未连接：%s" % (now - t0, st.error))
            else:
                axes = st.axes
                print("[%.1fs] 帧=%d  CH1=%4d CH2=%4d CH3=%4d CH4=%4d | "
                      "vx=%+.2f vy=%+.2f yaw=%+.2f 急停=%s | 开关=%s" % (
                          now - t0, st.frames,
                          axes[0], axes[1], axes[2], axes[3],
                          cmd.vx if cmd else 0.0,
                          cmd.vy if cmd else 0.0,
                          cmd.yaw if cmd else 0.0,
                          "是" if (cmd and cmd.estop) else "否",
                          " ".join(SW_CN.get(s, "?") for s in st.switches),
                      ))
        time.sleep(0.01)

    remote.close()
    st = last_state
    print("")
    if st is None or st.frames == 0:
        print("结果：没有收到任何有效 SBUS 帧。")
        print("       检查：接收机通电了吗？LED 是蓝色（SBUS 模式）吗？已对码吗？"
              "信号线接对脚了吗？共地了吗？波特率 100000 吗？")
        print("       可以再跑：python3 rc_console/rc_test.py --raw --port %s" % port)
        return 2
    print("结果：收到 %d 帧，通道值范围：" % st.frames)
    print("       CH1(转向)=%d  CH2(前后)=%d  CH4(横移)=%d  CH7(急停开关)=%d" % (
        st.axes[0], st.axes[1], st.axes[3], st.axes[6]))
    print("       急停在这 %.1f 秒内是否被触发过：%s" % (seconds, "是" if seen_estop else "否"))
    print("       如果上面这些值会随你的操作变化，遥控器这条链路就通了。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SBUS 遥控器测试（只读）")
    ap.add_argument("--port", default="", help="串口设备，默认自动找 /dev/ttyACM* /dev/ttyUSB*")
    ap.add_argument("--baud", type=int, default=100000, help="波特率，默认 100000")
    ap.add_argument("--seconds", type=float, default=3.0, help="测多少秒，默认 3")
    ap.add_argument("--raw", action="store_true", help="只打印原始字节，排查反相/波特率")
    args = ap.parse_args()

    port = args.port or guess_port()
    if not port:
        print("没找到任何串口设备（/dev/ttyACM* /dev/ttyUSB*）。")
        print("确认接收机 USB 线插好了，然后 ls /dev/ttyACM* /dev/ttyUSB* 再看。")
        return 1
    print("使用串口：%s" % port)
    if args.raw:
        return run_raw(port, args.baud, args.seconds)
    return run_normal(port, args.baud, args.seconds)


if __name__ == "__main__":
    sys.exit(main())