"""CAN 层自测（不需要硬件）。

用法：
    python selftest.py                    # 编码往返 + 回环假电机（全平台可跑）
    python selftest.py --bus socketcan:can0
    python selftest.py --bus dm:COM3      # 达妙串口（Windows 用 COMx）

退出码 0 表示全过。以后 C++ 版跑同一组用例，输出必须一致——这就是"对拍"。
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:  # Windows 控制台默认 GBK，统一成 UTF-8 免得中文乱码
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from rs03_frame import (  # noqa: E402
    Comm,
    RS02,
    RS03,
    build_ext_id,
    decode_fault,
    decode_feedback,
    decode_half,
    decode_unit,
    decode_version,
    encode_enable,
    encode_half,
    encode_mit,
    encode_read_param,
    encode_read_version,
    encode_save_param,
    encode_set_baudrate,
    encode_set_can_id,
    encode_unit,
    encode_write_param_f32,
    parse_ext_id,
)
from transport import (  # noqa: E402
    CanFrame,
    LingzuAtTransport,
    make_pair,
    open_transport,
)
from transport.lingzu_at import encode_at_frame, parse_at_frames  # noqa: E402
from fake_motors import FakeBus  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASS, FAIL
    if ok:
        PASS += 1
        print("  [PASS] %s %s" % (name, detail))
    else:
        FAIL += 1
        print("  [FAIL] %s %s" % (name, detail))


# --------------------------------------------------------------------- 用例
def test_encode_decode_roundtrip() -> None:
    print("\n[1] 编解码往返（量子化误差应 < 1 LSB）")
    cases = [
        ("零点", 0.0, RS03),
        ("正 1 rad", 1.0, RS03),
        ("负 1 rad", -1.0, RS03),
        ("上量程 12.5 rad", 12.5, RS03),
        ("下量程 -12.5 rad", -12.5, RS03),
        ("RS02 复用", 3.0, RS02),
    ]
    lsb = RS03.pos / 32767.0
    print("     RS03 位置 LSB = %.6f rad" % lsb)
    for label, value, lim in cases:
        raw = encode_half(value, lim.pos)
        back = decode_half(raw, lim.pos)
        err = abs(back - value)
        check(label, err <= lim.pos / 32767.0 + 1e-9,
              "→ %d → %.6f (误差 %.2e)" % (raw, back, err))

    for kp in (0.0, 50.0, 500.0, 2500.0, 5000.0):
        raw = encode_unit(kp, RS03.kp)
        back = decode_unit(raw, RS03.kp)
        check("Kp=%.0f" % kp, abs(back - kp) <= RS03.kp / 65535.0 + 1e-6,
              "→ %d → %.2f" % (raw, back))



def test_non_finite() -> None:
    """NaN / Inf 必须按 0 编码（不抛异常、不满量程），与 C++ 侧一致。"""
    nan = float("nan")
    for x in (nan, float("inf"), float("-inf")):
        check("NaN/Inf pos -> 0 位", encode_half(x, RS03.pos) == 32767, repr(x))
        check("NaN/Inf kp -> 0", encode_unit(x, RS03.kp) == 0, repr(x))
    ext_id, data = encode_mit(nan, nan, nan, nan, nan, 1)
    check("NaN 整帧不抛异常", len(data) == 8 and ext_id >= 0, "len=%d" % len(data))


def test_limits_clamp() -> None:
    print("\n[2] 越界输入必须被截断（不能回卷成反方向）")
    # v3 的编码公式是 int((x/P + 1) * 32767)，满量程落在 65534 而非 65535，
    # 解码 (65534/32767 - 1) 正好等于 +P，量程是完整覆盖的。
    raw = encode_half(100.0, RS03.pos)
    check("位置 +100 → 上限 65534", raw == 65534, "得到 %d" % raw)
    check("满量程解码回 +P", abs(decode_half(65534, RS03.pos) - RS03.pos) < 1e-9,
          "%.6f" % decode_half(65534, RS03.pos))
    raw = encode_half(-100.0, RS03.pos)
    check("位置 -100 → 下限", raw == 0, "得到 %d" % raw)
    raw = encode_unit(99999.0, RS03.kp)
    check("Kp 越界 → 65535", raw == 65535, "得到 %d" % raw)


def test_id_layout() -> None:
    print("\n[3] 29 位 ID 布局：类型<<24 | data2<<8 | id")
    ext_id, _ = encode_mit(0.0, 0.0, 0.0, 0.0, 0.0, motor_id=5)
    comm, data2, mid = parse_ext_id(ext_id)
    check("使能/运控类型", comm == Comm.OPERATION_CONTROL, "类型=%d" % comm)
    check("电机 ID 落在低 8 位", mid == 5, "ID=%d" % mid)
    check("力矩在 bit8..23", data2 == encode_half(0.0, RS03.torque),
          "data2=%d" % data2)
    ext_id, data = encode_mit(0.5, 0.0, 50.0, 1.5, 0.0, motor_id=7)
    check("数据区长 8 字节", len(data) == 8, "len=%d" % len(data))
    check("ID 唯一性", ext_id & 0xFF == 7, "0x%08X" % ext_id)


def test_feedback_decode() -> None:
    print("\n[4] 反馈帧解析（位置/速度/力矩/温度）")
    # 构造一帧：位置 +1.0 rad，速度 -2.0 rad/s，力矩 +3.0 N·m，温度 45.0℃
    import struct

    data = struct.pack(
        ">HHHH",
        encode_half(1.0, RS03.pos),
        encode_half(-2.0, RS03.vel),
        encode_half(3.0, RS03.torque),
        450,
    )
    fb = decode_feedback(build_ext_id(Comm.FEEDBACK, 0, 3), data)
    check("ID", fb.motor_id == 3, "id=%d" % fb.motor_id)
    check("位置", abs(fb.pos - 1.0) < 1e-3, "%.4f" % fb.pos)
    check("速度", abs(fb.vel + 2.0) < 1e-2, "%.4f" % fb.vel)
    check("力矩", abs(fb.torque - 3.0) < 1e-2, "%.4f" % fb.torque)
    check("温度", abs(fb.temperature - 45.0) < 1e-6, "%.1f" % fb.temperature)


def test_loopback_with_fake_motors() -> None:
    print("\n[5] 回环总线 + 假电机：一条指令能否走完全程")
    app, dev = make_pair()
    app.open()
    dev.open()
    bus = FakeBus(dev, motor_ids=[1, 2, 3])
    time.sleep(0.01)
    bus.pump()

    ext_id, data = encode_enable(1)
    check("使能帧发出", app.send(CanFrame(ext_id, data)), "")
    bus.pump()

    fb = None

    def spin(steps: int):
        """推进 steps 个 5 ms 周期，返回最后一个 ID=1 的反馈。"""
        nonlocal fb
        for _ in range(steps):
            app.send(CanFrame(*encode_mit(target, 0.0, 50.0, 3.5, 0.0, motor_id=1)))
            bus.pump()
            for frame in app.recv():
                comm, _, mid = parse_ext_id(frame.ext_id)
                if comm == Comm.FEEDBACK and mid == 1:
                    fb = decode_feedback(frame.ext_id, frame.data)
            time.sleep(0.005)

    target = 0.4
    spin(200)                                  # 200 × 5 ms = 1 s
    check("收到反馈", fb is not None, "")
    if fb is not None:
        check("电机朝目标运动（方向正确）", fb.pos > 0.1,
              "pos=%.4f（目标 %.2f）" % (fb.pos, target))
        check("未越界", abs(fb.pos) <= RS03.pos, "pos=%.4f" % fb.pos)

    # 反方向再验一次
    target = -0.4
    spin(300)                                  # 1.5 s
    check("反向也能动", fb is not None and fb.pos < 0.0,
          "pos=%.4f" % (fb.pos if fb else float("nan")))

    app.close()
    dev.close()


def test_lingzu_at() -> None:
    """灵足官方 USB-CAN 的 AT 串口协议（不需要硬件，纯字节对拍）。"""
    print("\n[7] 灵足 USB-CAN 串口 AT 协议（41 54 ... 0D 0A）")

    # 手册 3.3.5 样例：真实 ID 0x1200FD01，载荷 05 70 00 00 01 00 00 00
    sample = bytes.fromhex("41549007e80c0805700000010000000d0a")
    frame = CanFrame(0x1200FD01, bytes([0x05, 0x70, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00]))
    encoded = encode_at_frame(frame)
    check("手册样例帧编码逐字节相等", encoded == sample,
          "得到 %s" % encoded.hex(" "))
    check("编码帧长固定 17 字节", len(encoded) == 17 and len(sample) == 17,
          "len=%d" % len(encoded))

    packed = struct.unpack(">I", encoded[2:6])[0]
    check("扩展帧标志 bit2 + packed id", (packed & 0x04) == 0x04 and packed == 0x9007E80C,
          "packed=0x%08X" % packed)

    buf = bytearray(encoded)
    frames = parse_at_frames(buf)
    check("样例解码出一帧", len(frames) == 1, "n=%d" % len(frames))
    decoded = frames[0] if frames else None
    check("解码 ext_id=0x1200FD01",
          decoded is not None and decoded.ext_id == 0x1200FD01,
          "0x%08X" % (decoded.ext_id if decoded else 0))
    check("解码载荷与发送一致",
          decoded is not None and decoded.data == frame.data,
          decoded.data.hex(" ") if decoded else "")
    check("解码后缓冲区被消费干净", len(buf) == 0, "残余 %d 字节" % len(buf))

    # 乱码前缀：应搜索帧头重同步
    buf = bytearray(b"\x00\xff\xaa\x41\x13" + sample)
    frames = parse_at_frames(buf)
    check("乱码前缀后重同步", len(frames) == 1 and frames[0].ext_id == 0x1200FD01,
          "n=%d" % len(frames))

    # 截断：不足一帧时保留残余，补齐后同一帧仍能解出（不丢帧）
    buf = bytearray(sample[:10])
    frames = parse_at_frames(buf)
    check("截断缓冲暂不产帧且保留残余", frames == [] and len(buf) == 10,
          "残余 %d 字节" % len(buf))
    buf.extend(sample[10:])
    frames = parse_at_frames(buf)
    check("补齐后还原完整帧",
          len(frames) == 1 and frames[0].ext_id == 0x1200FD01 and len(buf) == 0,
          "n=%d 残余 %d" % (len(frames), len(buf)))

    # 坏帧尾：只丢 1 字节，后面的好帧仍能被找到
    bad = bytearray(sample)
    bad[-1] = 0xFF
    buf = bytearray(bad + sample)
    frames = parse_at_frames(buf)
    check("坏帧尾丢 1 字节重同步",
          len(frames) == 1 and frames[0].ext_id == 0x1200FD01 and len(buf) == 0,
          "n=%d" % len(frames))

    # 标准帧（扩展标志位 0）整帧跳过，但后面的扩展帧照常解析
    std = (b"\x41\x54" + struct.pack(">I", 0x123 << 3) + bytes([8])
           + bytes(8) + b"\x0d\x0a")
    buf = bytearray(std + sample)
    frames = parse_at_frames(buf)
    check("标准帧被跳过、扩展帧仍解析",
          len(frames) == 1 and frames[0].ext_id == 0x1200FD01 and len(buf) == 0,
          "n=%d" % len(frames))

    # 一次缓冲多帧：顺序与内容都不能乱
    f1 = CanFrame(0x1200FD01, bytes(range(8)))
    f2 = CanFrame(0x1200FD05, bytes([0x11] * 8))
    f3 = CanFrame(0x1200FD09, bytes([0x22, 0x33] + [0x00] * 6))
    buf = bytearray(encode_at_frame(f1) + encode_at_frame(f2) + encode_at_frame(f3))
    frames = parse_at_frames(buf)
    check("一次缓冲多帧顺序正确",
          [f.ext_id for f in frames] == [0x1200FD01, 0x1200FD05, 0x1200FD09]
          and [f.data for f in frames] == [f1.data, f2.data, f3.data],
          "ids=%s" % [hex(f.ext_id) for f in frames])

    # DLC < 8：载荷补 0 到 8 字节（base.CanFrame 的硬约束）
    raw = (b"\x41\x54" + struct.pack(">I", (0x1200FD01 << 3) | 0x04)
           + bytes([3]) + b"\xaa\xbb\xcc" + b"\x0d\x0a")
    frames = parse_at_frames(bytearray(raw))
    check("DLC<8 载荷补 0 到 8 字节",
          len(frames) == 1 and frames[0].data == b"\xaa\xbb\xcc\x00\x00\x00\x00\x00",
          frames[0].data.hex(" ") if frames else "")

    # DLC = 0：payload 全 0
    raw = (b"\x41\x54" + struct.pack(">I", (0x1200FD01 << 3) | 0x04)
           + bytes([0]) + b"\x0d\x0a")
    frames = parse_at_frames(bytearray(raw))
    check("DLC=0 载荷全 0",
          len(frames) == 1 and frames[0].data == b"\x00" * 8,
          frames[0].data.hex(" ") if frames else "")

    # 未打开串口：recv 返回 []，send 返回 False，不抛异常
    t = LingzuAtTransport("COM5")
    check("未打开串口 recv 返回 []", t.recv() == [] and not t.is_open, "")
    check("未打开串口 send 返回 False", t.send(frame) is False, "")
    t.close()
    t.close()
    check("close 可重复调用", not t.is_open, "")
    check("description 形如 at:COM5@921600", t.description == "at:COM5@921600",
          t.description)

    # 工厂：at / lingzu / robstride 三个别名，支持 @baud 覆盖
    t2 = open_transport("at:COM5@115200")
    check("工厂 at:COM5@115200 覆盖波特率",
          isinstance(t2, LingzuAtTransport) and t2.baudrate == 115200
          and t2.description == "at:COM5@115200", t2.description)
    t3 = open_transport("robstride:COM7")
    t4 = open_transport("lingzu:COM9@460800")
    check("工厂 robstride/lingzu 别名 + 默认 921600",
          isinstance(t3, LingzuAtTransport) and t3.baudrate == 921600
          and isinstance(t4, LingzuAtTransport) and t4.baudrate == 460800,
          "%s / %s" % (t3.description, t4.description))


def test_protocol_extras() -> None:
    """与 C++ selftest 用例 6 逐项对应（对拍）。"""
    print("\n[6] 协议扩展帧（故障/保存/波特率/版本/改ID/读写参数）")

    ext = build_ext_id(Comm.FAULT, 0, 9)
    ff = decode_fault(ext, bytes([0, 0, 0, 0x20, 0, 0, 0x01, 0]))
    check("故障帧电机 ID", ff.motor_id == 9, "ID=%d" % ff.motor_id)
    check("故障位解析", ff.fault_bits == 0x20, "bits=0x%X" % ff.fault_bits)
    check("警告位解析", ff.warning_bits == 0x100, "bits=0x%X" % ff.warning_bits)

    ext, data = encode_save_param(3, 1)
    comm, _, _ = parse_ext_id(ext)
    check("保存类型 22", comm == Comm.SAVE_PARAM and data[0] == 1,
          "类型=%d slot=%d" % (comm, data[0]))

    ext, data = encode_set_baudrate(3, 1)
    comm, _, _ = parse_ext_id(ext)
    check("波特率类型 23", comm == Comm.SET_BAUDRATE and data[0] == 1,
          "类型=%d index=%d" % (comm, data[0]))

    ext, data = encode_read_version(2)
    comm, _, _ = parse_ext_id(ext)
    check("版本请求：类型 4 + 0xC4", comm == Comm.STOP and data[1] == 0xC4,
          "类型=%d" % comm)
    check("版本号解析 0x01020304",
          decode_version(bytes([0, 0, 0x56, 1, 2, 3, 4, 0])) == 0x01020304, "")

    ext, data = encode_set_can_id(1, 17)
    comm, new_id, old_id = parse_ext_id(ext)
    check("改 ID：data2=新ID、低位=旧ID",
          comm == Comm.SET_CAN_ID and new_id == 17 and old_id == 1,
          "data2=%d id=%d" % (new_id, old_id))

    ext, data = encode_read_param(4, 0x7019)
    idx = struct.unpack("<H", data[:2])[0]
    check("读参数索引小端 0x7019", idx == 0x7019, "idx=0x%X" % idx)

    ext, data = encode_write_param_f32(4, 0x700B, 20.0)
    back = struct.unpack("<f", data[4:8])[0]
    check("写 float 小端往返", abs(back - 20.0) < 1e-6, "%.3f" % back)


def test_live_bus(spec: str) -> None:
    print("\n[6] 真总线：%s（发使能 + 0 力矩模式，看是否收到反馈）" % spec)
    bus = open_transport(spec)
    try:
        bus.open()
    except RuntimeError as exc:
        check("打开总线", False, str(exc))
        return
    print("     已打开：%s" % bus.description)

    ext_id, data = encode_enable(1)
    ok = bus.send(CanFrame(ext_id, data))
    check("发送使能帧", ok, "")

    ext_id, data = encode_mit(0.0, 0.0, 0.0, 2.0, 0.0, motor_id=1)
    got = 0
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        bus.send(CanFrame(ext_id, data))
        for frame in bus.recv():
            comm, _, mid = parse_ext_id(frame.ext_id)
            if comm == Comm.FEEDBACK:
                got += 1
                if got <= 3:
                    fb = decode_feedback(frame.ext_id, frame.data)
                    print("     ID %d pos=%.4f vel=%.3f tau=%.3f T=%.1f"
                          % (fb.motor_id, fb.pos, fb.vel, fb.torque,
                             fb.temperature))
        time.sleep(0.005)
    check("收到反馈帧", got > 0, "共 %d 帧" % got)
    bus.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="RS03 CAN 层自测")
    parser.add_argument("--bus", default="", help="真机总线，如 socketcan:can0 / dm:COM3")
    parser.add_argument("--skip-loop", action="store_true", help="跳过回环测试")
    args = parser.parse_args()

    print("=" * 60)
    print("RS03 CAN 层自测")
    print("=" * 60)

    test_encode_decode_roundtrip()
    test_limits_clamp()
    test_non_finite()
    test_id_layout()
    test_feedback_decode()
    test_protocol_extras()
    if not args.skip_loop:
        test_loopback_with_fake_motors()
    test_lingzu_at()
    if args.bus:
        test_live_bus(args.bus)

    print("\n" + "=" * 60)
    print("结果：%d 通过，%d 失败" % (PASS, FAIL))
    print("=" * 60)
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
