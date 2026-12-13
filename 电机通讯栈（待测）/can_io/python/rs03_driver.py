"""RS03 驱动层：在 rs03_frame（编解码）+ transport（传输）之上补两样东西。

1. **事务**：发一帧、等指定的回帧（按 comm 类型 + 电机 ID + 索引匹配），超时重试。
   rs03_frame 只会"编码/解码"，不会"等应答"；参数读写必须靠它。
2. **门面**：enable/disable/stop/set_zero/write_mit/read_feedback/read_param/
   write_param/save_param/read_version/apply_protection，一个类把台架上要用的动作包完。

用法：
    from rs03_driver import RS03Driver, make_transport
    bus = make_transport("dm:COM3")          # 或 "socketcan:can0"
    drv = RS03Driver(bus, motor_id=1)
    with drv:
        drv.enable()
        drv.write_mit(0.0, 0.0, kp=0.0, kd=1.0, torque=0.0)
        print(drv.read_feedback())
        print(drv.read_param_u32(0x7028))
        drv.stop()

单位与量程沿用 rs03_frame.RS03（位置 rad / 速度 rad/s / 力矩 N·m）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from rs03_frame import (  # noqa: F401  （Limits/Feedback 供类型标注）
    Comm,
    FaultFrame,
    Feedback,
    Limits,
    Param,
    RS03,
    build_ext_id,
    decode_fault,
    decode_feedback,
    decode_version,
    encode_enable,
    encode_mit,
    encode_read_param,
    encode_read_version,
    encode_save_param,
    encode_set_baudrate,
    encode_set_can_id,
    encode_set_zero,
    encode_stop,
    encode_write_param_f32,
    encode_write_param_u8,
    encode_write_param_u32,
    parse_ext_id,
    parse_param_value,
)
from transport.base import CanFrame, ICanTransport


# ------------------------------------------------------------------ 异常
class RS03Error(RuntimeError):
    """驱动层错误基类。"""


class RS03Timeout(RS03Error):
    """等应答超时。真机上最常见的原因是：波特率不对 / ID 不对 / 电机没上电。"""


class RS03Fault(RS03Error):
    """电机返回故障帧（Type 21）。"""


# ------------------------------------------------------------------ 传输工厂
def _parse_bitrate(text: str) -> int:
    t = text.strip().lower()
    if t in ("1m", "1000k", "1mbit"):
        return 1_000_000
    if t in ("500k", "0.5m"):
        return 500_000
    if t in ("250k",):
        return 250_000
    return int(t.rstrip("k")) * (1000 if t.endswith("k") else 1)


def make_transport(spec: str) -> ICanTransport:
    """把 "dm:COM3[@1M]" / "socketcan:can0[@1M]" / "loopback" 变成传输对象。"""
    spec = spec.strip()
    if spec == "loopback" or spec.startswith("loopback:"):
        from transport.loopback import LoopbackTransport

        return LoopbackTransport(spec)
    if spec.startswith("dm:"):
        from transport.dm_serial import DmSerialTransport

        rest = spec[3:]
        port, _, br = rest.partition("@")
        bitrate = _parse_bitrate(br) if br else 1_000_000
        return DmSerialTransport(port, can_bitrate=bitrate)
    if spec.startswith("socketcan:"):
        from transport.socketcan import SocketCanTransport

        rest = spec[len("socketcan:"):]
        ifname, _, br = rest.partition("@")
        bitrate = _parse_bitrate(br) if br else 1_000_000
        return SocketCanTransport(ifname, bitrate=bitrate)
    raise ValueError("不认识的传输描述：%r（用 dm:COM3 / socketcan:can0 / loopback）" % spec)


# ------------------------------------------------------------------ 参数值
@dataclass
class ParamValue:
    """一次参数回读。raw 是电机的 4 字节原样内容，别丢——真机对不上时它是唯一证据。"""

    index: int
    raw: bytes

    def as_u8(self) -> int:
        return self.raw[0] if self.raw else 0

    def as_u32(self) -> int:
        import struct

        return struct.unpack("<I", self.raw[:4].ljust(4, b"\x00"))[0]

    def as_f32(self) -> float:
        import struct

        return struct.unpack("<f", self.raw[:4].ljust(4, b"\x00"))[0]


# ------------------------------------------------------------------ 驱动
class RS03Driver:
    """一台 RS03 的门面 + 事务层。多条电机请各建一个实例、共用一个 transport。"""

    def __init__(
        self,
        transport: ICanTransport,
        motor_id: int,
        limits: Limits = RS03,
        timeout: float = 0.05,
        retries: int = 1,
        owns_transport: bool = False,
    ) -> None:
        self.transport = transport
        self.motor_id = motor_id
        self.limits = limits
        self.timeout = timeout
        self.retries = max(1, retries)
        self.owns_transport = owns_transport

    # ---------------------------------------------------------- 生命周期
    def __enter__(self) -> "RS03Driver":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        if self.owns_transport:
            self.transport.open()

    def close(self) -> None:
        if self.owns_transport:
            self.transport.close()

    # ---------------------------------------------------------- 事务核心
    def _recv_frames(self) -> List[CanFrame]:
        try:
            return list(self.transport.recv())
        except Exception:  # 传输层的"暂时没帧"不该中断调用方
            return []

    def _wait_for(self, match, timeout: float) -> CanFrame:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for frame in self._recv_frames():
                comm, _, mid = parse_ext_id(frame.ext_id)
                if mid != self.motor_id:
                    continue
                if match(comm, frame.data):
                    return frame
            time.sleep(0.0005)
        raise RS03Timeout(
            "电机 %d 在 %.0f ms 内没有应答（检查：波特率/ID/上电/CAN 线）"
            % (self.motor_id, timeout * 1000)
        )

    def _transact(self, ext_id: int, data: bytes, match, what: str) -> CanFrame:
        last_err: Optional[Exception] = None
        for _ in range(self.retries):
            self.transport.send(CanFrame(ext_id, data))
            try:
                return self._wait_for(match, self.timeout)
            except RS03Timeout as exc:  # 重试前把残留帧读掉
                last_err = exc
        raise RS03Timeout("%s失败：%s" % (what, last_err))

    # ---------------------------------------------------------- 运动
    def enable(self, clear_fault: bool = True) -> None:
        ext_id, data = encode_enable(self.motor_id, clear_fault)
        self.transport.send(CanFrame(ext_id, data))

    def stop(self, clear_fault: bool = False) -> None:
        ext_id, data = encode_stop(self.motor_id, clear_fault)
        self.transport.send(CanFrame(ext_id, data))

    def set_zero(self) -> None:
        ext_id, data = encode_set_zero(self.motor_id)
        self.transport.send(CanFrame(ext_id, data))

    def set_can_id(self, new_id: int, verify: bool = True) -> None:
        """改 ID 后旧 ID 不再应答，所以这里改完就把 self.motor_id 切过去。"""
        ext_id, data = encode_set_can_id(self.motor_id, new_id)
        self.transport.send(CanFrame(ext_id, data))
        time.sleep(0.05)
        if verify:
            old = self.motor_id
            self.motor_id = new_id
            try:
                self.read_param(Param.MECH_POS, timeout=0.2)
            finally:
                self.motor_id = old
            self.motor_id = new_id
        else:
            self.motor_id = new_id

    def write_mit(
        self,
        pos: float,
        vel: float = 0.0,
        kp: float = 0.0,
        kd: float = 0.0,
        torque: float = 0.0,
    ) -> None:
        ext_id, data = encode_mit(pos, vel, kp, kd, torque, self.motor_id, self.limits)
        self.transport.send(CanFrame(ext_id, data))

    def read_feedback(self, timeout: Optional[float] = None) -> Feedback:
        frame = self._wait_for(
            lambda comm, data: comm == Comm.FEEDBACK,
            self.timeout if timeout is None else timeout,
        )
        return decode_feedback(frame.ext_id, frame.data, self.limits)

    # ---------------------------------------------------------- 参数（请求-应答）
    def read_param(self, index: int, timeout: Optional[float] = None) -> ParamValue:
        ext_id, data = encode_read_param(self.motor_id, index)
        want = index & 0xFFFF

        def match(comm: int, payload: bytes) -> bool:
            if comm != Comm.FEEDBACK:
                return False
            got, _ = parse_param_value(payload)
            # 与 hardware._is_param_reply 同一判定：普通反馈的 data[2:4] 不是 0,
            # 否则 pos_u16 恰等于参数索引时会被误当参数应答（第 7 轮 P2）。
            return got == want and payload[2:4] == b"\x00\x00"

        frame = self._transact(
            ext_id, data, match, "读参数 0x%04X " % want
        )
        got, raw = parse_param_value(frame.data)
        return ParamValue(index=got, raw=raw)

    def read_param_u8(self, index: int) -> int:
        return self.read_param(index).as_u8()

    def read_param_u32(self, index: int) -> int:
        return self.read_param(index).as_u32()

    def read_param_f32(self, index: int) -> float:
        return self.read_param(index).as_f32()

    def write_param_u8(self, index: int, value: int, verify: bool = True) -> None:
        ext_id, data = encode_write_param_u8(self.motor_id, index, value)
        self.transport.send(CanFrame(ext_id, data))
        if verify:
            self._verify_param(index, float(value), "u8")

    def write_param_u32(self, index: int, value: int, verify: bool = True) -> None:
        ext_id, data = encode_write_param_u32(self.motor_id, index, value)
        self.transport.send(CanFrame(ext_id, data))
        if verify:
            self._verify_param(index, float(value), "u32")

    def write_param_f32(self, index: int, value: float, verify: bool = True) -> None:
        ext_id, data = encode_write_param_f32(self.motor_id, index, value)
        self.transport.send(CanFrame(ext_id, data))
        if verify:
            self._verify_param(index, float(value), "f32")

    def _verify_param(self, index: int, expect: float, kind: str) -> None:
        """写后回读：手册里 Type 18 不保证有应答，回读是唯一可靠的确认。"""
        pv = self.read_param(index)
        if kind == "u32":
            got = float(pv.as_u32())
        elif kind == "f32":
            got = pv.as_f32()
        else:
            got = float(pv.as_u8())
        if abs(got - expect) > max(1e-6, abs(expect) * 1e-6):
            raise RS03Error(
                "参数 0x%04X 回读不一致：写 %r，读回 %r" % (index, expect, got)
            )

    def save_param(self, slot: int = 1) -> None:
        ext_id, data = encode_save_param(self.motor_id, slot)
        self.transport.send(CanFrame(ext_id, data))

    def read_version(self, timeout: Optional[float] = None) -> int:
        ext_id, data = encode_read_version(self.motor_id)

        def match(comm: int, payload: bytes) -> bool:
            return comm in (Comm.STOP, Comm.FEEDBACK) and len(payload) >= 7 and payload[2] == 0x56

        frame = self._transact(
            ext_id, data, match, "读版本 "
        )
        return decode_version(frame.data)

    def set_baudrate(self, index: int) -> None:
        ext_id, data = encode_set_baudrate(self.motor_id, index)
        self.transport.send(CanFrame(ext_id, data))

    # ---------------------------------------------------------- 保护参数
    def apply_protection(
        self,
        torque_nm: Optional[float] = None,
        speed_rads: Optional[float] = None,
        can_timeout_ms: Optional[int] = None,
    ) -> int:
        """写 0x700B 力矩上限 / 0x7017 速度上限 / 0x7028 超时（1 tick = 50 µs）。

        返回成功项数。can_timeout_ms=0 表示"禁用超时"——单电机台架必须 0，
        否则发完一帧立刻超时 reset。
        """
        done = 0
        if torque_nm is not None:
            self.write_param_f32(Param.LIMIT_TORQUE, float(torque_nm))
            done += 1
        if speed_rads is not None:
            self.write_param_f32(Param.LIMIT_SPEED, float(speed_rads))
            done += 1
        if can_timeout_ms is not None:
            ticks = max(0, min(20000, int(round(float(can_timeout_ms) * 20))))
            self.write_param_u32(Param.CAN_TIMEOUT, ticks)
            done += 1
        return done

    # ---------------------------------------------------------- 诊断
    def read_fault(self, timeout: Optional[float] = None) -> Optional[FaultFrame]:
        try:
            frame = self._wait_for(
                lambda comm, data: comm == Comm.FAULT,
                self.timeout if timeout is None else timeout,
            )
        except RS03Timeout:
            return None
        return decode_fault(frame.ext_id, frame.data)

    def stats(self) -> str:
        base = self.transport.stats() if hasattr(self.transport, "stats") else str(self.transport)
        return "motor=%d %s" % (self.motor_id, base)


# ------------------------------------------------------------------ 扫描
def scan_ids(
    transport: ICanTransport,
    ids: range,
    timeout: float = 0.05,
) -> List[Tuple[int, bool]]:
    """逐个 ID 读 0x7019（机械位置），有应答就是在线。返回 [(id, 在线)]。"""
    out: List[Tuple[int, bool]] = []
    for mid in ids:
        drv = RS03Driver(transport, mid, timeout=timeout, retries=1)
        try:
            drv.read_param(Param.MECH_POS)
            out.append((mid, True))
        except RS03Error:
            out.append((mid, False))
    return out
