"""给 fake_motors 补"参数读写/版本读取"应答，用来在没有真机时验证驱动层事务。

fake_motors 只实现 MIT/使能/停止三类帧；参数类（Type 17/18/22）在真机上走的是
"请求-应答"，不补的话 rs03_driver.read_param() 在回环上永远超时。

这里用子类扩展，不改原文件（原文件是 8 位编码的历史文件，改动风险大）。
"""

from __future__ import annotations

import struct
from typing import Dict, List

from fake_motors import FakeBus, FakeMotor
from rs03_frame import Comm, Param, build_ext_id, parse_ext_id
from transport.base import CanFrame

# 每个参数的宽度（u8/u32/f32）——Type 18 的 data[4:8] 解释方式取决于参数表，
# 这里只列台架会用到的几个；未知索引按 4 字节原样回显。
_PARAM_KIND = {
    0x7005: "u8",   # run_mode
    0x700B: "f32",  # 力矩上限
    0x7017: "f32",  # 速度上限
    0x7018: "f32",  # 电流上限
    0x7019: "f32",  # 机械位置（只读）
    0x701B: "f32",  # 机械速度（只读）
    0x701C: "f32",  # 母线电压（只读）
    0x7028: "u32",  # CAN 超时（1 tick = 50 µs，20 tick = 1 ms）
    0x7029: "u8",   # 零位标志（只读）
}


class ParamFakeMotor(FakeMotor):
    def __init__(self, *args, version=(0, 2, 2, 0), **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.version = tuple(version)
        self.pending: List[CanFrame] = []
        self.saved = False
        self.zero_offset = 0.0
        self.params: Dict[int, float] = {
            0x7005: 0.0,
            0x700B: 17.0,
            0x7017: 20.0,
            0x7018: 12.0,
            0x7028: 0.0,
            0x7029: 0.0,
            0x701C: 22.4,
        }

    # ---- 读值（位置/速度是动态的）
    def _get(self, index: int) -> float:
        if index == Param.MECH_POS:
            return self.pos
        if index == Param.MECH_VEL:
            return self.vel
        return self.params.get(index, 0.0)

    def _pack(self, index: int) -> bytes:
        kind = _PARAM_KIND.get(index, "u32")
        val = self._get(index)
        if kind == "u8":
            return struct.pack("<B", int(val) & 0xFF) + b"\x00" * 3
        if kind == "f32":
            return struct.pack("<f", float(val))
        return struct.pack("<I", int(val) & 0xFFFFFFFF)

    def on_frame(self, ext_id: int, data: bytes) -> bool:
        comm, _, mid = parse_ext_id(ext_id)
        if mid != self.motor_id:
            return False
        if comm == Comm.READ_PARAM:
            index = struct.unpack("<H", bytes(data[:2]))[0]
            payload = bytearray(8)
            payload[0:2] = struct.pack("<H", index)
            payload[4:8] = self._pack(index)
            self.pending.append(
                CanFrame(build_ext_id(Comm.FEEDBACK, 0, self.motor_id), bytes(payload))
            )
            return True
        if comm == Comm.WRITE_PARAM:
            index = struct.unpack("<H", bytes(data[:2]))[0]
            kind = _PARAM_KIND.get(index, "u32")
            raw = bytes(data[4:8])
            if kind == "f32":
                self.params[index] = struct.unpack("<f", raw)[0]
            elif kind == "u8":
                self.params[index] = float(raw[0])
            else:
                self.params[index] = float(struct.unpack("<I", raw)[0])
            return True
        if comm == Comm.SAVE_PARAM:
            self.saved = True
            return True
        if comm == Comm.SET_ZERO:
            # 把当前位置当作零点：后续位置反馈从这里重新计
            self.zero_offset = self.pos
            return True
        if comm == Comm.STOP and len(data) > 1 and data[1] == 0xC4:
            payload = bytes([0, 0, 0x56]) + bytes(self.version) + b"\x00"
            self.pending.append(
                CanFrame(build_ext_id(Comm.STOP, 0, self.motor_id), payload)
            )
            return True
        return super().on_frame(ext_id, data)


class ParamFakeBus(FakeBus):
    def __init__(self, transport, motor_ids, limits=None, dt: float = 0.005, version=(0, 2, 2, 0)) -> None:
        kwargs = {}
        if limits is not None:
            kwargs["limits"] = limits
        super().__init__(transport, motor_ids, dt=dt, **kwargs)
        # 逐台量程必须带进 ParamFakeMotor：否则 --model rs-02 在回环里仍是 RS03 表，
        # 编码用 RS02、解码用 RS03，速度/转矩会差 2~3 倍（A 报告 P1-7）。
        if limits is None:
            # 与 FakeBus 默认一致：不给 = 全部 RS03
            from fake_motors import RS03

            per_motor = [RS03] * len(motor_ids)
        elif isinstance(limits, (list, tuple)):
            per_motor = list(limits)
            if len(per_motor) != len(motor_ids):
                raise ValueError("limits 列表必须与 motor_ids 等长")
        else:
            per_motor = [limits] * len(motor_ids)
        self.motors = {
            mid: ParamFakeMotor(mid, per_motor[i], version=version)
            for i, mid in enumerate(motor_ids)
        }

    def pump(self) -> int:
        n = super().pump()
        sent = 0
        for motor in self.motors.values():
            while motor.pending:
                self.transport.send(motor.pending.pop(0))
                sent += 1
        self.frames_out += sent
        return n

