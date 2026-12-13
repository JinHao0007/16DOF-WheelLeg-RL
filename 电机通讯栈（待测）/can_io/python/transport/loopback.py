"""内存回环传输（无硬件、跨平台）。

用途：
  - 在 Windows / 没插适配器的机器上跑通"发帧 → 假电机应答 → 收帧"全链路
  - 单测里替换真总线

语义与真总线一致：A 端 send 的帧出现在 B 端的 recv 里，反之亦然。
"""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple

from .base import CanFrame, ICanTransport


class LoopbackTransport(ICanTransport):
    def __init__(self, desc: str = "loopback", peer: "LoopbackTransport" = None) -> None:
        self._open = False
        self._desc = desc
        self._inbox: Deque[CanFrame] = deque()
        self._peer = peer
        self.peer_inbox: Deque[CanFrame] = self._inbox  # 供对端写入

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False
        self._inbox.clear()

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def description(self) -> str:
        return self._desc

    # ------------------------------------------------------------------ 收发
    def send(self, frame: CanFrame) -> bool:
        if not self._open:
            return False
        target = self._peer._inbox if self._peer is not None else self._inbox
        target.append(frame)
        return True

    def recv(self) -> List[CanFrame]:
        if not self._open:
            return []
        out = list(self._inbox)
        self._inbox.clear()
        return out


def make_pair() -> Tuple[LoopbackTransport, LoopbackTransport]:
    """返回 (业务端, 设备端) 一对互连的回环传输。"""
    a = LoopbackTransport("loopback:app")
    b = LoopbackTransport("loopback:dev", peer=a)
    a._peer = b
    return a, b
