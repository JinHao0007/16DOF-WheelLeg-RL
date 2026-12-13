"""CAN 传输层接口（Python）。

所有"数据从哪来"的差异（SocketCAN / 达妙 USB 串口 / 内存回环）都关在
ICanTransport 的实现里。上层业务（观测拼接、MIT 编解码、安全逻辑）只认下面
五个方法，将来迁移到 C++ 时按类平移即可。

约定（非常重要，与 C++ 侧 can_transport.hpp 完全一致）：
  - ext_id 是 29 位标识符，**不含** CAN_EFF_FLAG / 帧类型位
  - data 固定 8 字节，不足补 0，超长报错
  - recv() 非阻塞：没有帧时返回空列表，不抛异常
  - send() 返回是否真的写出去（总线满/串口写失败返回 False，不抛异常）
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import List

DLC = 8
EXT_ID_MAX = 0x1FFFFFFF


@dataclass(frozen=True)
class CanFrame:
    """一帧扩展 CAN 帧。data 必须正好 8 字节（不足由构造方补 0）。"""

    ext_id: int
    data: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.data, (bytes, bytearray)):
            raise TypeError("data 必须是 bytes")
        if not 0 <= self.ext_id <= EXT_ID_MAX:
            raise ValueError("ext_id 越界: 0x%X" % self.ext_id)
        if len(self.data) != DLC:
            raise ValueError("data 必须 8 字节，收到 %d" % len(self.data))


class ICanTransport(abc.ABC):
    """总线抽象。实现类只负责"打开/关闭/发/收"。"""

    @abc.abstractmethod
    def open(self) -> None:
        """打开总线；失败抛 RuntimeError（附可执行的排查命令）。"""

    @abc.abstractmethod
    def close(self) -> None:
        """关闭总线，可重复调用。"""

    @abc.abstractmethod
    def send(self, frame: CanFrame) -> bool:
        """发送一帧；返回 False 表示没有发出去（不抛异常）。"""

    @abc.abstractmethod
    def recv(self) -> List[CanFrame]:
        """取走当前所有已到达的帧（非阻塞）。"""

    @property
    @abc.abstractmethod
    def is_open(self) -> bool:
        ...

    @property
    @abc.abstractmethod
    def description(self) -> str:
        """人类可读的标识，用于日志，例如 "socketcan:can0" 。"""

    def __enter__(self) -> "ICanTransport":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
