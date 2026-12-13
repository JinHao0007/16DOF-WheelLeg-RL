"""达妙（DM）USB-CAN 串口传输实现。

协议逐字段照搬仓库里验证过的实现：
  RC_WheelLeg/05_software/real/sim2real/vendored/drivers/usb_can_adapter.py

发送帧（30 字节，小端）：
    55 AA 1E CMD | count(4) | interval_ms(4) | id_type | can_id(4) | ftype | len | 00 00 | data(8) | crc
    CMD = 0x01 要求设备回帧 / 0x03 不回帧
接收帧（16 字节）：
    AA | CMD | fmt(len:6|ide:1|rtr:1) | can_id(4, LE) | data(8) | 55

与 SocketCanTransport 的区别只在"帧怎么塞进 USB"，上层不可见。
依赖：pyserial（`pip install pyserial`）。
"""

from __future__ import annotations

import struct
import time
from typing import List, Optional

from .base import CanFrame, ICanTransport, DLC

SEND_HEADER = b"\x55\xAA"
SEND_FRAME_LEN = 30
RECV_HEADER = 0xAA
RECV_TAIL = 0x55
RECV_FRAME_LEN = 16

# set_can_baudrate 的索引表（0 = 1000 kbps），完整表见厂商文档
BAUDRATE_INDEX = {
    1_000_000: 0,
    800_000: 1,
    666_667: 2,
    500_000: 3,
    250_000: 4,
    125_000: 5,
}


class DmSerialTransport(ICanTransport):
    def __init__(
        self,
        port: str,
        baudrate: int = 921600,
        can_bitrate: int = 1_000_000,
        request_feedback: bool = True,
        timeout: float = 0.0,
        debug: bool = False,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.can_bitrate = can_bitrate
        self.request_feedback = request_feedback
        self.timeout = timeout
        self.debug = debug
        self._ser = None
        self._buf = bytearray()
        self._tx_count = 0

    # ---------------------------------------------------------------- 生命周期
    def open(self) -> None:
        try:
            import serial  # 延迟导入：只有用达妙时才需要 pyserial
        except ImportError:
            raise RuntimeError(
                "缺少 pyserial，请执行：pip install pyserial"
            ) from None

        ser = serial.Serial()
        ser.port = self.port
        ser.baudrate = self.baudrate
        ser.timeout = self.timeout
        ser.write_timeout = 0.05
        try:
            ser.open()
        except Exception as exc:  # noqa: BLE001 - 串口异常类型多且无公共基类
            raise RuntimeError("打开串口 %s 失败：%s" % (self.port, exc)) from None
        self._ser = ser
        self._buf.clear()

        # 适配器上电默认波特率可能是 500k，必须显式设成 1M
        idx = BAUDRATE_INDEX.get(self.can_bitrate)
        if idx is None:
            raise RuntimeError("不支持的 CAN 波特率：%d" % self.can_bitrate)
        self.set_can_baudrate(idx)

    def close(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            finally:
                self._ser = None

    @property
    def is_open(self) -> bool:
        return self._ser is not None

    @property
    def description(self) -> str:
        return "dm:%s@%dk" % (self.port, self.can_bitrate // 1000)

    # ------------------------------------------------------------------ 控制
    def set_can_baudrate(self, index: int) -> None:
        """发送 `55 05 <index> AA 55` 并等生效（厂商要求 100 ms）。"""
        assert self._ser is not None
        self._ser.write(bytes([0x55, 0x05, index & 0xFF, 0xAA, 0x55]))
        time.sleep(0.1)

    # ------------------------------------------------------------------ 收发
    def send(self, frame: CanFrame) -> bool:
        if self._ser is None:
            return False
        self._tx_count = (self._tx_count + 1) & 0xFFFFFFFF
        cmd = 0x01 if self.request_feedback else 0x03
        buf = bytearray(SEND_FRAME_LEN)
        buf[0] = 0x55
        buf[1] = 0xAA
        buf[2] = 0x1E
        buf[3] = cmd
        buf[4:8] = struct.pack("<I", 1)          # 发送次数
        buf[8:12] = struct.pack("<I", 10)        # 重发间隔 ms
        buf[12] = 1                              # 扩展帧
        buf[13:17] = struct.pack("<I", frame.ext_id)
        buf[17] = 0                              # 非远程帧
        buf[18] = DLC
        buf[21:29] = bytes(frame.data)
        buf[29] = 0                              # CRC 占位
        try:
            self._ser.write(buf)
            return True
        except Exception:  # noqa: BLE001
            return False

    def recv(self) -> List[CanFrame]:
        out: List[CanFrame] = []
        if self._ser is None:
            return out
        try:
            waiting = self._ser.in_waiting
            if waiting:
                self._buf.extend(self._ser.read(waiting))
        except Exception:  # noqa: BLE001
            return out

        while True:
            frame = self._pop_frame()
            if frame is None:
                break
            out.append(frame)
        return out

    def _pop_frame(self) -> Optional[CanFrame]:
        """从缓冲区切出一帧完整数据；不足一帧返回 None。"""
        buf = self._buf
        while len(buf) >= RECV_FRAME_LEN:
            try:
                idx = buf.index(RECV_HEADER)
            except ValueError:
                del buf[:]
                return None
            if idx > 0:
                del buf[:idx]
                if len(buf) < RECV_FRAME_LEN:
                    return None
            if buf[RECV_FRAME_LEN - 1] != RECV_TAIL:
                del buf[:1]                      # 假帧头，跳过一位继续找
                continue
            raw = bytes(buf[:RECV_FRAME_LEN])
            del buf[:RECV_FRAME_LEN]
            if self.debug:
                print("[dm] rx", raw.hex())

            fmt = raw[2]
            data_len = fmt & 0x3F
            ide = bool((fmt >> 6) & 0x01)
            if not ide:                          # 只关心扩展帧
                continue
            can_id = struct.unpack("<I", raw[3:7])[0]
            data_len = min(data_len, DLC)
            payload = raw[7 : 7 + data_len]
            payload += b"\x00" * (DLC - len(payload))
            return CanFrame(can_id & 0x1FFFFFFF, payload)
        return None
