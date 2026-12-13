"""灵足（RobStride / 灵足时代）官方 USB-CAN 模块的串口 AT 协议传输实现。

协议依据：RS03 用户手册 3.3.5 节 "Communication box instruction example"
（_ref/RS03_manual.txt 第 1076-1097 行）的样例帧：

    41 54 90 07 e8 0c 08 05 70 00 00 01 00 00 00 0d 0a
    |--| |----------| |  |--------------------| |----|
    帧头   packed id   DLC        payload         帧尾

逐字段：
  - 帧头：41 54（2 字节）
  - can_id：4 字节**大端**，packed = (ext_id << 3) | 0x04；
    bit2 是扩展帧标志。样例 0x9007E80C >> 3 = 0x1200FD01。
  - DLC：1 字节（0..8）
  - 载荷：DLC 字节（手册样例 8 字节）
  - 帧尾：0D 0A（2 字节）
  - 整帧长度 = 2 + 4 + 1 + DLC + 2，DLC=8 时固定 17 字节。

串口波特率：**手册没有给出 AT 模式下的串口波特率**。本实现默认 921600
（沿袭达妙适配器的常用值），**该默认值未在真实硬件上实测**，请按实物
确认后用 spec 覆盖，例如 open_transport("at:COM5@115200")。

与 DmSerialTransport 一样，上层只看到 CanFrame；固定 8 字节 data 由
base.CanFrame 保证，发帧时 DLC 恒为 8，收帧时不足 8 字节补 0。
"""

from __future__ import annotations

import struct
from typing import List

from .base import DLC, CanFrame, ICanTransport

AT_HEADER = b"\x41\x54"
AT_TAIL = b"\x0d\x0a"
AT_EXT_FLAG = 0x04
AT_HEADER_LEN = len(AT_HEADER)          # 2
AT_ID_LEN = 4
AT_FRAME_LEN = 2 + 4 + 1 + DLC + 2      # DLC=8 时 17
DEFAULT_BAUDRATE = 921600               # 手册未给出，未实测，见模块 docstring


def encode_at_frame(frame: CanFrame) -> bytes:
    """把一帧 CanFrame 编码成 AT 协议串口字节（DLC=8，固定 17 字节）。

    packed can_id = (ext_id << 3) | 0x04，大端写入。扩展帧标志恒置位。
    """
    packed = ((frame.ext_id & 0x1FFFFFFF) << 3) | AT_EXT_FLAG
    out = bytearray(AT_FRAME_LEN)
    out[0:2] = AT_HEADER
    out[2:6] = struct.pack(">I", packed)
    out[6] = DLC
    out[7:15] = bytes(frame.data)
    out[15:17] = AT_TAIL
    assert len(out) == AT_FRAME_LEN
    return bytes(out)


def parse_at_frames(buf: bytearray) -> List[CanFrame]:
    """从 buf 中就地切出所有完整帧，返回解析出的帧列表。

    - 支持帧头搜索重同步：帧头前的乱码被丢弃。
    - DLC 支持 0..8；载荷不足 8 字节补 0。
    - 帧尾校验失败时只丢 1 字节，继续向后找帧头。
    - 非扩展帧（packed id 的 bit2 为 0）整帧消费后跳过。
    - 不足一帧的残余留在 buf 里，等下次数据到达后继续解析。
    """
    out: List[CanFrame] = []
    while True:
        idx = buf.find(AT_HEADER)
        if idx < 0:
            # 没有完整帧头：只保留末尾可能是半个帧头的 0x41，其余丢弃
            if buf and buf[-1] == AT_HEADER[0]:
                del buf[: len(buf) - 1]
            else:
                buf.clear()
            break
        if idx > 0:
            del buf[:idx]
        # 帧头 + 4 字节 can_id + 1 字节 DLC 至少 7 字节才能判长度
        if len(buf) < 7:
            break
        dlc = buf[6]
        if dlc > DLC:
            del buf[:1]                     # 假帧头/非法 DLC，跳过一位继续找
            continue
        total = 2 + AT_ID_LEN + 1 + dlc + 2
        if len(buf) < total:
            break                           # 半帧：保留残余
        if buf[total - 2 : total] != AT_TAIL:
            del buf[:1]                     # 坏帧尾：丢 1 字节重同步
            continue
        packed = struct.unpack(">I", bytes(buf[2:6]))[0]
        payload = bytes(buf[7 : 7 + dlc]) + b"\x00" * (DLC - dlc)
        del buf[:total]
        if not (packed & AT_EXT_FLAG):
            continue                        # 标准帧：本层不关心
        ext_id = (packed >> 3) & 0x1FFFFFFF
        out.append(CanFrame(ext_id, payload))
    return out


class LingzuAtTransport(ICanTransport):
    """灵足官方 USB-CAN 的 AT 串口传输。

    spec 形如 "at:COM5" 或 "at:COM5@115200"（@ 后为串口波特率）。
    """

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = 0.0,
        debug: bool = False,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.debug = debug
        self._ser = None
        self._buf = bytearray()

    # ---------------------------------------------------------------- 生命周期
    def open(self) -> None:
        try:
            import serial  # 延迟导入：只有用 AT 传输时才需要 pyserial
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
            raise RuntimeError(
                "打开串口 %s 失败：%s（AT 波特率默认 %d 未实测，可用 %s@115200 覆盖）"
                % (self.port, exc, self.baudrate, self.description)
            ) from None
        self._ser = ser
        self._buf.clear()

    def close(self) -> None:
        ser = self._ser
        self._ser = None
        if ser is not None:
            try:
                ser.close()
            except Exception:  # noqa: BLE001 - 关闭失败也不应打断上层
                pass
        self._buf.clear()

    @property
    def is_open(self) -> bool:
        return self._ser is not None

    @property
    def description(self) -> str:
        return "at:%s@%d" % (self.port, self.baudrate)

    # ------------------------------------------------------------------ 收发
    def send(self, frame: CanFrame) -> bool:
        if self._ser is None:
            return False
        try:
            self._ser.write(encode_at_frame(frame))
            return True
        except Exception:  # noqa: BLE001 - 写失败只上报 False
            return False

    def recv(self) -> List[CanFrame]:
        if self._ser is None:
            return []
        try:
            waiting = self._ser.in_waiting
            if waiting:
                self._buf.extend(self._ser.read(waiting))
        except Exception:  # noqa: BLE001
            return []
        frames = parse_at_frames(self._buf)
        if self.debug and frames:
            for f in frames:
                print("[at] rx 0x%08X %s" % (f.ext_id, f.data.hex()))
        return frames
