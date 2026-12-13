"""SocketCAN 传输实现（Linux，零第三方依赖）。

对应 C++ 侧 rc::SocketCanTransport。两者行为必须一致：
  - 打开时不做波特率配置（波特率由 `ip link` 设置，属系统配置）
  - 非阻塞收发
  - 只接受/发送扩展帧（RS03 全部用 29 位 ID）

依赖：Python 3.8+ 的 socket 模块（AF_CAN 仅在 Linux 存在）。
Jetson / Ubuntu 上无需安装任何包。
"""

from __future__ import annotations

import socket
import struct
import time
from typing import List

from .base import CanFrame, ICanTransport, DLC

CAN_EFF_FLAG = 0x80000000
CAN_RTR_FLAG = 0x40000000
CAN_ERR_FLAG = 0x20000000
CAN_EFF_MASK = 0x1FFFFFFF

# struct can_frame = can_id(u32) + can_dlc(u8) + pad(3) + data(8) = 16 字节
_CAN_FRAME_FMT = "<IB3x8s"
_CAN_MTU = 16

_SETUP_HINT = (
    "SocketCAN 接口 {dev} 不可用。请先执行：\n"
    "  sudo ip link set {dev} type can bitrate 1000000\n"
    "  sudo ip link set {dev} up\n"
    "虚拟总线可改用：\n"
    "  sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 up"
)


class SocketCanTransport(ICanTransport):
    def __init__(self, ifname: str = "can0", bitrate: int = 1_000_000) -> None:
        self.ifname = ifname
        self.bitrate = bitrate
        self._sock = None

    # ---------------------------------------------------------------- 生命周期
    def open(self) -> None:
        if not hasattr(socket, "AF_CAN"):
            raise RuntimeError("当前 Python 不支持 AF_CAN（非 Linux 环境）")
        try:
            ifindex = socket.if_nametoindex(self.ifname)
        except OSError:
            raise RuntimeError(_SETUP_HINT.format(dev=self.ifname)) from None
        if ifindex <= 0:
            raise RuntimeError(_SETUP_HINT.format(dev=self.ifname))

        sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            sock.bind((self.ifname,))
        except OSError as exc:
            sock.close()
            raise RuntimeError(
                _SETUP_HINT.format(dev=self.ifname) + "\n底层错误：%s" % exc
            ) from None
        sock.settimeout(0.0)
        self._sock = sock

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    @property
    def is_open(self) -> bool:
        return self._sock is not None

    @property
    def description(self) -> str:
        return "socketcan:%s@%dk" % (self.ifname, self.bitrate // 1000)

    # ------------------------------------------------------------------ 收发
    def send(self, frame: CanFrame) -> bool:
        if self._sock is None:
            return False
        raw = struct.pack(
            _CAN_FRAME_FMT, frame.ext_id | CAN_EFF_FLAG, DLC, bytes(frame.data)
        )
        try:
            self._sock.send(raw)
            return True
        except (BlockingIOError, InterruptedError, OSError):
            return False

    def recv(self) -> List[CanFrame]:
        out: List[CanFrame] = []
        if self._sock is None:
            return out
        for _ in range(256):  # 单次调用最多清 256 帧，防止饿死其他任务
            try:
                raw = self._sock.recv(_CAN_MTU)
            except (BlockingIOError, InterruptedError):
                break
            except OSError:
                break
            if len(raw) != _CAN_MTU:
                continue
            can_id, dlc, data = struct.unpack(_CAN_FRAME_FMT, raw)
            if not (can_id & CAN_EFF_FLAG):      # 忽略标准帧
                continue
            if can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG):
                continue                          # 忽略远程帧 / 错误帧
            dlc = min(dlc, DLC)
            payload = data[:dlc] + b"\x00" * (DLC - dlc)
            out.append(CanFrame(can_id & CAN_EFF_MASK, payload))
        return out


# ---------------------------------------------------------------------- 便捷函数
def poll_until(transport: ICanTransport, timeout_s: float) -> List[CanFrame]:
    """在 timeout_s 内持续收帧（给台架脚本用；实时循环里不要用）。"""
    deadline = time.monotonic() + timeout_s
    frames: List[CanFrame] = []
    while time.monotonic() < deadline:
        frames.extend(transport.recv())
        time.sleep(0.001)
    return frames
