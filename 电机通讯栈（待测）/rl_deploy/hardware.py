"""硬件层：电机总线 + IMU。把 can_io 的帧层包成一个"能读写 16 个关节"的对象。

两个实现共用一个接口（spec 决定用哪个）：
    loopback            内存回环 + 假电机（无需任何硬件，Windows 可跑）
    socketcan:can0      真 SocketCAN（需 ip link set can0 up type can bitrate 1000000）
    dm:COM3             达妙 USB-CAN 串口

v0.9.0：spec 可以是一条总线，也可以是多条总线的列表（如 can1 + can2）。
整机 16 个关节分布在多条总线上时，用 bus_of（16 个条目，每个关节挂第几条总线）
告诉 MotorBus 该往哪条线发、该从哪条线收——CAN ID 在两条线上可以重复
（每条线各自 1..8 是真实拓扑，不是配置错误）。
"""

from __future__ import annotations

import math
import os
import struct
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

_HERE = os.path.dirname(os.path.abspath(__file__))
_CAN_IO = os.path.join(os.path.dirname(_HERE), "can_io", "python")
if _CAN_IO not in sys.path:
    sys.path.insert(0, _CAN_IO)

from rs03_frame import (
    decode_fault,  # noqa: E402
    Comm,
    Limits,
    Param,
    RS03,
    decode_feedback,
    encode_enable,
    encode_mit,
    encode_read_param,
    encode_stop,
    parse_param_value,
    encode_write_param_f32,
    encode_write_param_u32,
    parse_ext_id,
)
from transport import CanFrame, make_pair, open_transport  # noqa: E402
from transport.base import ICanTransport  # noqa: E402


@dataclass
class MotorReading:
    pos: List[float] = field(default_factory=lambda: [0.0] * 16)
    vel: List[float] = field(default_factory=lambda: [0.0] * 16)
    torque: List[float] = field(default_factory=lambda: [0.0] * 16)
    temperature: List[float] = field(default_factory=lambda: [25.0] * 16)
    fresh: List[bool] = field(default_factory=lambda: [False] * 16)
    # 连续多少帧没收到该关节的反馈（0 = 本帧收到了）。安全层的超时判定用它，
    # 而不是用 fresh —— fresh 只表示"这一帧收到过"，不会自动清零（象限 III-6）。
    age_steps: List[int] = field(default_factory=lambda: [0] * 16)
    # 母线电压（V，来自 0x701C 参数读回；0 = 没读到）。安全层用 04 的 min_bus_voltage 判欠压。
    bus_voltage: float = 0.0
    bus_voltage_steps: int = 0  # 距离上次成功读电压过了多少步（>0 表示数据变旧）
    # 故障码（Type 21 的 fault_bits；0 = 正常）。有非零位时安全层直接跳闸。
    faults: List[int] = field(default_factory=lambda: [0] * 16)


# 参数地址白名单：用来把"参数应答"和"普通反馈"区分开（见 read()）
_PARAM_INDEXES = {v for k, v in vars(Param).items() if k.isupper()}


def _is_param_reply(data: bytes) -> bool:
    """FEEDBACK 帧是不是参数应答：索引在 Param 白名单里，且 data[2:4]==0。

    不能用 0x70xx 前缀粗筛（calf≈-2.5 rad 时普通反馈的 LE 索引也可能落在 0x70xx）。
    """
    try:
        idx = int.from_bytes(data[0:2], "little")
    except Exception:
        return False
    return idx in _PARAM_INDEXES and data[2:4] == b"\x00\x00"


class MotorBus:
    """16 个关节的读写口。索引 = 动作顺序（腿 0..11，轮 12..15）。

    spec: 一条总线字符串（"loopback" / "socketcan:can1" / "dm:COM5"），或总线列表。
    bus_of: 16 个整数，bus_of[i] = 第 i 个关节挂第几条总线（0 = spec[0]）。
            spec 只有一条时可省略；多条总线时必须给。
    """

    def __init__(
        self,
        spec: Union[str, Sequence[str]] = "loopback",
        ids: Optional[List[int]] = None,
        limits: Union[Limits, List[Limits]] = RS03,
        direction: Optional[List[int]] = None,
        zero_offset: Optional[List[float]] = None,
        bus_of: Optional[Sequence[int]] = None,
    ) -> None:
        if isinstance(spec, str):
            self._specs = [spec]
            self.spec = spec
        else:
            self._specs = [str(s) for s in spec]
            if not self._specs:
                raise ValueError("spec 至少一条总线")
            self.spec = ",".join(self._specs)
        self.ids = ids or list(range(1, 17))
        if len(self.ids) != 16:
            raise ValueError("必须正好 16 个 id，收到 %d" % len(self.ids))
        # 电机系 ↔ 关节系 的映射：motor = dir*joint + zero（象限 IV-3 修正）。
        # 读回时反向换算，所以 obs/控制/日志全程都在关节系，与训练一致。
        self._dir = [int(x) for x in (direction or [1] * 16)]
        self._zero = [float(x) for x in (zero_offset or [0.0] * 16)]
        if len(self._dir) != 16 or len(self._zero) != 16:
            raise ValueError("direction/zero_offset 必须各 16 个")
        # B2-14：direction=0 会在 read() 里除零；只允许 ±1
        if any(d not in (1, -1) for d in self._dir):
            raise ValueError("direction 只能是 +1/-1，收到 %r" % (self._dir,))
        if any(not math.isfinite(z) for z in self._zero):
            raise ValueError("zero_offset 必须全部有限，收到 %r" % (self._zero,))
        # 混装（12×RS03 腿 + 4×RS02 轮）：limits 可以是单张表（全部同型），
        # 也可以是 16 张表（逐台按型号选）。统一展开成 self._limits。
        if isinstance(limits, Limits):
            self._limits = [limits] * 16
        else:
            self._limits = list(limits)
            if len(self._limits) != 16:
                raise ValueError("limits 列表必须 16 个，收到 %d" % len(self._limits))
        self.limits = limits
        # 总线维度（v0.9.0）：每个关节挂第几条总线。单总线默认全 0。
        if bus_of is None:
            if len(self._specs) != 1:
                raise ValueError(
                    "多条总线必须给 bus_of（16 个总线索引，0..%d）" % (len(self._specs) - 1)
                )
            self._bus_of = [0] * 16
        else:
            self._bus_of = [int(b) for b in bus_of]
            if len(self._bus_of) != 16:
                raise ValueError("bus_of 必须 16 个，收到 %d" % len(self._bus_of))
            for i, b in enumerate(self._bus_of):
                if b < 0 or b >= len(self._specs):
                    raise ValueError(
                        "bus_of[%d]=%d 超出总线数 %d（合法 0..%d）"
                        % (i, b, len(self._specs), len(self._specs) - 1)
                    )
        self._groups = [[i for i in range(16) if self._bus_of[i] == b]
                        for b in range(len(self._specs))]
        self._transports: List[Optional[ICanTransport]] = [None] * len(self._specs)
        self._fakes: List[object] = [None] * len(self._specs)
        self._fake = None  # 兼容旧单总线引用（loopback 时指向第 0 条）
        self._reading = MotorReading()
        self._inflight: dict = {}   # (bus, mid, index) -> deadline；期间同 key FEEDBACK 视为应答
        self._seq: List[int] = [0] * 16
        self._last_tx = 0
        self._last_rx = 0
        self._tx_errors = 0
        # read_param 期间收到的普通反馈先攒着，按总线分开，返回给下一次 read()（B2-19）
        self._pending_frames: List[List[CanFrame]] = [[] for _ in range(len(self._specs))]
        self._idx: dict = {}  # (bus, mid) -> 关节索引
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._idx = {(self._bus_of[i], self.ids[i]): i for i in range(16)}

    def bus_count(self) -> int:
        return len(self._specs)

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> None:
        loop = [s.startswith("loopback") for s in self._specs]
        if any(loop) and not all(loop):
            raise ValueError("不能在同一 MotorBus 里混用 loopback 与真总线：%r" % (self._specs,))
        if all(loop):
            self._open_loopback()
        else:
            self._open_real()
        self._rebuild_index()

    def _open_loopback(self) -> None:
        from fake_motors import FakeBus

        for b in range(len(self._specs)):
            group = self._groups[b]
            if not group:
                continue
            ids_b = [self.ids[i] for i in group]
            if len(set(ids_b)) != len(ids_b):
                # 同一条仿真总线里 id 撞号：改成该总线内唯一的合成 ID（真机允许跨线同号）。
                base = 101 + b * 100
                for k, i in enumerate(group):
                    self.ids[i] = base + k
                ids_b = [self.ids[i] for i in group]
                print("[总线] loopback 第 %d 条同线 id 重复，改用仿真 ID %r" % (b, ids_b))
            app, dev = make_pair()
            app.open()
            dev.open()
            self._transports[b] = app
            self._fakes[b] = FakeBus(dev, ids_b, [self._limits[i] for i in group])
        if len(self._specs) == 1:
            self._fake = self._fakes[0]

    def _open_real(self) -> None:
        for b, spec in enumerate(self._specs):
            group = self._groups[b]
            ids_b = [self.ids[i] for i in group]
            # 同一条总线内 id 必须唯一（否则 feedback 无法区分）；跨总线同号合法。
            if len(set(ids_b)) != len(ids_b):
                raise ValueError("第 %d 条总线（%s）内 id 重复：%r" % (b, spec, ids_b))
            t = open_transport(spec)
            t.open()
            self._transports[b] = t

    def close(self) -> None:
        for b, t in enumerate(self._transports):
            if t is not None:
                try:
                    t.close()
                except Exception:  # noqa: BLE001
                    pass
                self._transports[b] = None
        self._fakes = [None] * len(self._specs)
        self._fake = None

    # ------------------------------------------------------------------ 指令
    def enable_all(self) -> int:
        n = 0
        for i, mid in enumerate(self.ids):
            ext_id, data = encode_enable(mid)
            n += 1 if self._send(i, ext_id, data) else 0
        return n

    def stop_all(self) -> int:
        n = 0
        for i, mid in enumerate(self.ids):
            ext_id, data = encode_stop(mid)
            n += 1 if self._send(i, ext_id, data) else 0
        # B6-P2：停止命令意味着驱动器故障会清；主机侧锁存也必须清，
        # 否则「故障消失但不再发 0 位故障帧」会让安全层永久跳闸。
        self._reading.faults = [0] * len(self.ids)
        return n

    @staticmethod
    def _at(value, i, default=None):
        """标量原样返回；16 元素列表按索引取。长度/元素错误直接抛，绝不半途生效。"""
        if value is None:
            return default
        if isinstance(value, (list, tuple)):
            if len(value) != 16:
                raise ValueError("逐台限幅列表必须 16 个值，收到 %d 个" % len(value))
            v = value[i]
            if v is None:
                raise ValueError("逐台限幅列表第 %d 个是 None（要跳过请整体传标量）" % i)
            return v
        return value

    def _bus_for_mid(self, mid: int, bus: Optional[int] = None) -> int:
        """按电机 id 找它挂的总线；跨总线同号且未显式给 bus → 报错（不能猜）。"""
        if bus is not None:
            b = int(bus)
            if b < 0 or b >= len(self._specs):
                raise ValueError("bus=%d 超出总线数 %d" % (b, len(self._specs)))
            return b
        hits = sorted({self._bus_of[i] for i in range(16) if self.ids[i] == mid})
        if len(hits) == 1:
            return hits[0]
        if not hits:
            return 0  # 未知 id：交给第 0 条线，让发送失败计数（与旧行为一致）
        raise ValueError("电机 id %d 同时挂在多条总线上（%r），必须显式给 bus=" % (mid, hits))

    def write_param_f32(self, mid: int, index: int, value: float,
                        bus: Optional[int] = None) -> bool:
        """写单个 float 参数（台架/回读校验用）。返回是否发出。"""
        ext_id, data = encode_write_param_f32(mid, index, float(value))
        return self._send_on(self._bus_for_mid(mid, bus), ext_id, data)

    def write_param_u32(self, mid: int, index: int, value: int,
                        bus: Optional[int] = None) -> bool:
        """写单个 uint32 参数（0x7028 等）。"""
        ext_id, data = encode_write_param_u32(mid, index, int(value))
        return self._send_on(self._bus_for_mid(mid, bus), ext_id, data)

    def apply_protection(self, torque_nm=None, speed_rads=None, can_timeout_ms=None) -> int:
        """把电机侧限幅写进驱动器（掉电丢失，每次上电都必须重发）。返回成功帧数。

        A 报告 P1-2：04 的 limits.protection 原来没有任何消费者，填了也不生效。
        混装（12×RS03 腿 + 4×RS02 轮）时，三个参数都可以传 16 个值的列表：
        腿写 20 N·m，轮写 15 N·m（RS02 额定 17，留余量）。
        """
        n = 0
        for i, mid in enumerate(self.ids):
            torque_nm_i = self._at(torque_nm, i)
            speed_rads_i = self._at(speed_rads, i)
            can_timeout_ms_i = self._at(can_timeout_ms, i)
            if torque_nm_i is not None:
                ext_id, data = encode_write_param_f32(mid, Param.LIMIT_TORQUE, float(torque_nm_i))
                n += 1 if self._send(i, ext_id, data) else 0
            if speed_rads_i is not None:
                ext_id, data = encode_write_param_f32(mid, Param.LIMIT_SPEED, float(speed_rads_i))
                n += 1 if self._send(i, ext_id, data) else 0
            if can_timeout_ms_i is not None:
                # 0x7028 是 uint32：单位 1 tick = 50 µs（20 tick = 1 ms），20000 = 1 s，0 = 禁用
                ticks = max(0, min(20000, int(round(float(can_timeout_ms_i) * 20.0))))
                ext_id, data = encode_write_param_u32(mid, Param.CAN_TIMEOUT, ticks)
                n += 1 if self._send(i, ext_id, data) else 0
        return n

    def write(
        self,
        pos: List[float],
        vel: List[float],
        kp: List[float],
        kd: List[float],
        tau: Optional[List[float]] = None,
    ) -> int:
        """一次发 16 帧 MIT。返回成功发出的帧数。"""
        tau = tau or [0.0] * 16
        sent = 0
        for i, mid in enumerate(self.ids):
            d, z = self._dir[i], self._zero[i]
            ext_id, data = encode_mit(
                d * pos[i] + z, d * vel[i], kp[i], kd[i], d * tau[i], mid, self._limits[i]
            )
            sent += 1 if self._send(i, ext_id, data) else 0
        self._last_tx = sent
        return sent

    # ------------------------------------------------------------------ 反馈
    def read(self) -> MotorReading:
        """取走当前所有反馈帧，更新读数。没有帧的关节保持上一次的值。"""
        for fake in self._fakes:
            if fake is not None:
                fake.pump()
        for i in range(len(self._reading.fresh)):
            self._reading.fresh[i] = False
        frames_by_bus: List[List[CanFrame]] = []
        for b in range(len(self._specs)):
            frames = self._pending_frames[b]
            self._pending_frames[b] = []
            t = self._transports[b]
            if t is not None:
                frames = frames + list(t.recv())
            frames_by_bus.append(frames)
        if not any(frames_by_bus):
            for i in range(len(self._reading.age_steps)):
                self._reading.age_steps[i] += 1
            self._last_rx = 0
            self._reading.bus_voltage_steps += 1
            return self._reading
        got = 0
        for b, frames in enumerate(frames_by_bus):
            for frame in frames:
                comm, _, mid = parse_ext_id(frame.ext_id)
                idx = self._idx.get((b, mid))
                if idx is None:
                    continue
                if comm == Comm.FAULT:
                    # P1（第 4 轮）：驱动器故障帧以前被完全丢弃，过流/欠压/编码器故障进不了安全层
                    # B6-P0：协议层 decode_fault 的定义是 data[0:4] 大端 32 位故障位、
                    # data[4:8] 警告位；以前取 data[6:8] 小端，等于把 warning 的低 16 位
                    # 当故障 → 安全层该跳不跳、不该跳乱跳。
                    try:
                        self._reading.faults[idx] = int(decode_fault(frame.ext_id, frame.data).fault_bits)
                    except Exception:  # noqa: BLE001
                        self._reading.faults[idx] = 1
                    continue
                if comm != Comm.FEEDBACK:
                    continue
                # P0（第 4 轮）：参数应答（FEEDBACK + 索引小端 + 0000 + 4 字节值）不能当普通反馈解码，
                # 否则 pos/温度会被解成巨大值，安全层会误报"过热 4589℃"。
                if len(frame.data) >= 8 and _is_param_reply(frame.data):
                    continue
                fb = decode_feedback(frame.ext_id, frame.data, self._limits[idx])
                d, z = self._dir[idx], self._zero[idx]
                self._reading.pos[idx] = (fb.pos - z) / d
                self._reading.vel[idx] = fb.vel / d
                self._reading.torque[idx] = fb.torque * d
                # B6-P1：反馈帧里也有 6 位故障位；不跟随就会「故障消失仍永久锁死」。
                self._reading.faults[idx] = int(fb.faults)
                self._reading.temperature[idx] = fb.temperature
                self._reading.fresh[idx] = True
                self._reading.age_steps[idx] = 0
                self._seq[idx] += 1
                got += 1
        for i in range(len(self._reading.fresh)):
            if not self._reading.fresh[i]:
                self._reading.age_steps[i] += 1
        self._last_rx = got
        self._reading.bus_voltage_steps += 1
        return self._reading

    def clear_pending(self) -> None:
        """清掉遗留帧（reset 时用，避免旧参数应答污染复位后的第一帧）。"""
        for frames in self._pending_frames:
            frames.clear()
        self._inflight.clear()

    def seq(self) -> List[int]:
        return list(self._seq)

    # ------------------------------------------------------------------ 内部
    def _send_on(self, bus: int, ext_id: int, data: bytes) -> bool:
        t = self._transports[bus] if 0 <= bus < len(self._transports) else None
        if t is None:
            self._tx_errors += 1
            return False
        try:
            ok = t.send(CanFrame(ext_id, data))
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            # B2-02：发送失败必须计数，控制环据此锁存"通信已丢"，而不是继续以为在发。
            self._tx_errors += 1
        return ok

    def _send(self, i: int, ext_id: int, data: bytes) -> bool:
        return self._send_on(self._bus_of[i], ext_id, data)

    # ------------------------------------------------------------------ 参数
    def read_param(self, mid: int, index: int, timeout: float = 0.05,
                   kind: str = "f32", bus: Optional[int] = None) -> Optional[float]:
        """读参数（请求-应答）。kind: f32 / u32 / u8，决定 data[4:8] 怎么解。

        P0（第 3 轮）：应答帧是 Comm.FEEDBACK（驱动器与假电机都这样回），
        不是 Comm.STOP；并且 parse_param_value 返回 (index, raw_bytes)，
        不按类型解码就会把 bytes 当数值用。这两点错了会让真机永远读不到电压。
        """
        b = self._bus_for_mid(mid, bus)
        t = self._transports[b]
        if t is None:
            return None
        ext_id, data = encode_read_param(mid, index)
        if not self._send_on(b, ext_id, data):
            return None
        want = index & 0xFFFF
        deadline = time.monotonic() + timeout
        self._inflight[(b, mid, want)] = deadline
        while time.monotonic() < deadline:
            fake = self._fakes[b]
            if fake is not None:
                fake.pump()                # 回环：假电机在这里产生应答
            frames = list(t.recv())
            for k, frame in enumerate(frames):
                comm, _, sender = parse_ext_id(frame.ext_id)
                # B6-P1：只按 index 匹配会把普通反馈误当参数应答——轮子 pos_u16
                # 恰好等于 0x701C 时就会返回一个假的母线电压，锁存成永久欠压。
                # 必须同时满足「索引小端 + data[2:4]==0」的参数应答格式。
                if (comm == Comm.FEEDBACK and sender == mid and len(frame.data) >= 8
                        and _is_param_reply(frame.data)):
                    got, raw = parse_param_value(frame.data)
                    if got == want:
                        # 第 9 轮 P2：同批里排在应答后面的帧必须放回缓存，
                        # 原实现另开一次 recv()，把这一批剩下的帧丢了。
                        self._pending_frames[b].extend(frames[k + 1:])
                        self._inflight.pop((b, mid, want), None)
                        if kind == "f32":
                            return struct.unpack("<f", raw)[0]
                        if kind == "u8":
                            return float(raw[0])
                        return float(struct.unpack("<I", raw)[0])
                # 其它帧（普通反馈）留给下一次 read()，不能吞掉
                self._pending_frames[b].append(frame)
            time.sleep(0.002)
        self._inflight.pop((b, mid, want), None)   # B6-P1：超时也要清，否则记录永久增长
        return None

    def read_bus_voltage(self, timeout: float = 0.05, sample: Optional[int] = None) -> float:
        """读 0x701C 母线电压：所有总线、逐台取最小值（最接近欠压的那台），读不到返回 0。

        sample=N 时只问整体前 N 台：母线电压是总线级量，各台读数相同，
        运行中每秒轮询没必要扫 16 台（最坏 16×50ms 会卡住 50Hz 循环）。
        多总线时注意：前 N 台可能只覆盖一条线，但每条线电压应一致，够用。
        """
        ids = self.ids if sample is None else self.ids[: max(1, int(sample))]
        volts = []
        for mid in ids:
            v = self.read_param(mid, Param.VBUS, timeout=timeout, kind="f32",
                                bus=self._bus_of[self.ids.index(mid)])
            # parse_param_value 对 f32 返回 float；NaN/异常值一律丢弃
            if v is not None and math.isfinite(v) and 0.0 < v < 100.0:
                volts.append(v)
        return min(volts) if volts else 0.0

    def stats(self) -> str:
        return "已打开 %s（%d 条总线）| 上次发送 %d 帧 / 收到 %d 帧 | 发送失败累计 %d" % (
            self.spec,
            len(self._specs),
            self._last_tx,
            self._last_rx,
            self._tx_errors,
        )


class ImuSource:
    """IMU 接口。真机上换成 Odin / 独立 IMU，这里只要求给 角速度 + 重力。

    available=False 表示"这不是真 IMU"：姿态保护与重力观测都不可信，
    真机路径必须拒绝启动（B2-01），而不是让 StaticImu 假装永远水平。
    """

    available: bool = False
    stamp: float = 0.0

    def read(self) -> Tuple[List[float], List[float]]:
        """→ (gyro rad/s, projected_gravity 机体系单位向量)。"""
        raise NotImplementedError


class SerialImu(ImuSource):
    """占位：真实 IMU 的串口/网口协议还没定（型号未拍板）。

    真机前必须把它换成具体实现（读一帧 → gyro/gravity + 时间戳），
    否则 --imu serial 会在这里明确失败，而不是悄悄退回 StaticImu。
    """

    available = False

    def __init__(self, port: str) -> None:
        self.port = port

    def read(self) -> Tuple[List[float], List[float]]:
        raise NotImplementedError(
            "SerialImu(%s) 尚未实现：需要先确定 IMU 型号与协议（见 05 §5）" % self.port
        )


class StaticImu(ImuSource):
    """静止且水平：gyro=0，重力=[0,0,-1]。

    v0.7.6：`available=False` 表示"真机上没有 IMU，姿态保护不可用"；
    loopback 用 `StaticImu(available=True)`，让控制环能在回环里进入 RUN。
    """

    def __init__(self, available: bool = False):
        self.available = bool(available)

    def read(self) -> Tuple[List[float], List[float]]:
        return [0.0, 0.0, 0.0], [0.0, 0.0, -1.0]
