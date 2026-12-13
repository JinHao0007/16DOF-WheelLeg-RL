"""CAN 传输层工厂：用一行字符串选实现。

    open_transport("socketcan:can0")
    open_transport("dm:/dev/ttyACM0")
    open_transport("at:COM5@115200")    # 灵足 USB-CAN，@ 后为串口波特率
    open_transport("loopback")          # 单端，自环
"""

from __future__ import annotations

from typing import Optional

from .base import CanFrame, DLC, ICanTransport
from .loopback import LoopbackTransport, make_pair
from .socketcan import SocketCanTransport, poll_until
from .dm_serial import DmSerialTransport
from .lingzu_at import DEFAULT_BAUDRATE, LingzuAtTransport

__all__ = [
    "CanFrame",
    "DLC",
    "ICanTransport",
    "SocketCanTransport",
    "DmSerialTransport",
    "LingzuAtTransport",
    "LoopbackTransport",
    "make_pair",
    "poll_until",
    "open_transport",
]


def _parse_port_and_baud(arg: str) -> tuple:
    """拆 "COM5@115200" -> ("COM5", 115200)；没有 @ 时用默认波特率。"""
    port, sep, baud_text = arg.rpartition("@")
    if not sep:
        return arg, DEFAULT_BAUDRATE
    try:
        baud = int(baud_text)
    except ValueError:
        raise ValueError(
            "AT 串口波特率不合法：%r（应为 at:COM5@921600 形式）" % arg
        ) from None
    if baud <= 0:
        raise ValueError("AT 串口波特率必须为正：%r" % arg)
    if not port:
        raise ValueError("AT 传输缺少串口名：%r（应形如 at:COM5@921600）" % arg)
    return port, baud


def open_transport(spec: str, bitrate: int = 1_000_000) -> ICanTransport:
    """spec 形如 kind:arg，kind ∈ {socketcan, dm, at, lingzu, robstride, loopback}。"""
    kind, _, arg = spec.partition(":")
    kind = kind.strip().lower()
    if kind in ("socketcan", "sc"):
        return SocketCanTransport(arg or "can0", bitrate)
    if kind in ("dm", "dm_serial", "serial"):
        return DmSerialTransport(arg, can_bitrate=bitrate)
    if kind in ("at", "lingzu", "robstride"):
        port, baud = _parse_port_and_baud(arg)
        return LingzuAtTransport(port, baud)
    if kind in ("loopback", "lb", ""):
        t = LoopbackTransport("loopback:%s" % (arg or "self"))
        return t
    raise ValueError(
        "未知传输类型：%s（可选 socketcan / dm / at / lingzu / robstride / loopback）"
        % kind
    )
