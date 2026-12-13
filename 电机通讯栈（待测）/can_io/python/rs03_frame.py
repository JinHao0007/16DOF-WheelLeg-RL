"""RS03 帧层：29 位扩展 ID + MIT 编解码（纯函数，零依赖）。

与 RC_WheelLeg v3 的 `writeOperationFrame()` / 读循环逐字段一致：
    ext_id  = (comm_type << 24) | (data2 << 8) | motor_id
    data[0:2]= pos_u16   data[2:4]= vel_u16   data[4:6]= kp_u16   data[6:8]= kd_u16
    data2   = torque_u16

量程来自《RS03 用户手册 20261030》P42：
    位置 ±4π = ±12.566 rad   速度 ±20 rad/s   力矩 ±60 N·m
    Kp 0~5000               Kd 0~100

注意：这 5 个量程**同时决定编码和解码**。换电机型号只改 Limits，
但改错一个数值时电机不会报错，只会"没劲"或"像钢棍"——所以下面同时留了
RS02 的旧量程用于回归对拍（旧项目跑过的数据必须能原样复现）。
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, Tuple

DLC = 8
POS_LIMIT_4PI = 12.566370614359172
U16_MAX = 65535
U16_MID = 32767


# --------------------------------------------------------------------- 通信类型
class Comm:
    OPERATION_CONTROL = 1   # 运控（MIT）
    FEEDBACK = 2            # 反馈
    ENABLE = 3              # 使能
    STOP = 4                # 停止 / 清故障
    SET_ZERO = 6            # 设机械零位
    SET_CAN_ID = 7          # 改 CAN ID
    READ_PARAM = 17         # 读参数
    WRITE_PARAM = 18        # 写参数（掉电丢失）
    FAULT = 21              # 故障帧
    SAVE_PARAM = 22         # 保存参数
    SET_BAUDRATE = 23       # 改波特率


# ------------------------------------------------------------------- 参数地址
class Param:
    RUN_MODE = 0x7005
    LIMIT_TORQUE = 0x700B
    LIMIT_SPEED = 0x7017
    LIMIT_CURRENT = 0x7018
    MECH_POS = 0x7019
    MECH_VEL = 0x701B
    VBUS = 0x701C
    CAN_TIMEOUT = 0x7028
    ZERO_STA = 0x7029
    EPS_CAN_TIME = 0x7026


@dataclass(frozen=True)
class Limits:
    """一台电机的物理量程（编码/解码共用）。"""

    pos: float
    vel: float
    torque: float
    kp: float
    kd: float

    @property
    def name(self) -> str:
        return "pos±%.3f vel±%.1f tau±%.1f kp%.0f kd%.0f" % (
            self.pos, self.vel, self.torque, self.kp, self.kd,
        )


RS03 = Limits(POS_LIMIT_4PI, 20.0, 60.0, 5000.0, 100.0)
RS02 = Limits(POS_LIMIT_4PI, 44.0, 17.0, 500.0, 5.0)   # 仅用于回归对拍

MODELS: Dict[str, Limits] = {"rs-03": RS03, "rs-02": RS02}


# --------------------------------------------------------------------- 编解码

def _finite(x: float) -> float:
    """NaN / Inf 一律按 0 处理。

    库层防线：`int(float("nan"))` 会抛 ValueError 打断整个控制环；
    C++ 侧同函数原本会把 nan 编码成满量程。两边统一为 0（等价于"不动"），
    真正的"该不该动"由 control_loop 的安全状态机决定。
    """
    return x if math.isfinite(x) else 0.0


def encode_half(x: float, half_range: float) -> int:
    """物理值 → u16（中点 32767 对应 0）。截断，与 C++ 侧保持一致。"""
    x = _finite(x)
    ratio = x / half_range
    if ratio < -1.0:
        ratio = -1.0
    elif ratio > 1.0:
        ratio = 1.0
    raw = int((ratio + 1.0) * U16_MID)
    return max(0, min(U16_MAX, raw))


def decode_half(raw: int, half_range: float) -> float:
    """u16 → 物理值。"""
    return (float(raw) / U16_MID - 1.0) * half_range


def encode_unit(x: float, full_range: float) -> int:
    """Kp / Kd：0..limit → 0..65535。"""
    x = _finite(x)
    ratio = x / full_range
    if ratio < 0.0:
        ratio = 0.0
    elif ratio > 1.0:
        ratio = 1.0
    return max(0, min(U16_MAX, int(ratio * U16_MAX)))


def decode_unit(raw: int, full_range: float) -> float:
    return float(raw) / U16_MAX * full_range


# ------------------------------------------------------------------- ID 组装
def build_ext_id(comm_type: int, data2: int = 0, motor_id: int = 0) -> int:
    return ((comm_type & 0x1F) << 24) | ((data2 & 0xFFFF) << 8) | (motor_id & 0xFF)


def parse_ext_id(ext_id: int) -> Tuple[int, int, int]:
    """→ (comm_type, data2, motor_id)。"""
    return (ext_id >> 24) & 0x1F, (ext_id >> 8) & 0xFFFF, ext_id & 0xFF


# ---------------------------------------------------------------------- MIT
def encode_mit(
    pos: float,
    vel: float,
    kp: float,
    kd: float,
    tau: float,
    motor_id: int,
    limits: Limits = RS03,
) -> Tuple[int, bytes]:
    """位置/速度 + Kp/Kd + 前馈力矩 → (扩展 ID, 8 字节数据)。"""
    data = struct.pack(
        ">HHHH",
        encode_half(pos, limits.pos),
        encode_half(vel, limits.vel),
        encode_unit(kp, limits.kp),
        encode_unit(kd, limits.kd),
    )
    tau_u16 = encode_half(tau, limits.torque)
    return build_ext_id(Comm.OPERATION_CONTROL, tau_u16, motor_id), data


@dataclass
class Feedback:
    motor_id: int
    pos: float
    vel: float
    torque: float
    temperature: float
    mode: int = 0
    faults: int = 0


def decode_feedback(ext_id: int, data: bytes, limits: Limits = RS03) -> Feedback:
    """解析 Type 2 反馈帧。"""
    if len(data) != DLC:
        raise ValueError("反馈帧必须 8 字节")
    pos_u, vel_u, tau_u, temp_u = struct.unpack(">HHHH", data)
    raw_mode = (ext_id >> 22) & 0x03
    faults = (ext_id >> 16) & 0x3F
    return Feedback(
        motor_id=ext_id & 0xFF,
        pos=decode_half(pos_u, limits.pos),
        vel=decode_half(vel_u, limits.vel),
        torque=decode_half(tau_u, limits.torque),
        temperature=temp_u * 0.1,
        mode=raw_mode,
        faults=faults,
    )


# ------------------------------------------------------------- 非 MIT 命令帧
def encode_enable(motor_id: int, clear_fault: bool = True) -> Tuple[int, bytes]:
    return build_ext_id(Comm.ENABLE, 0, motor_id), bytes([1 if clear_fault else 0] + [0] * 7)


def encode_stop(motor_id: int, clear_fault: bool = True) -> Tuple[int, bytes]:
    return build_ext_id(Comm.STOP, 0, motor_id), bytes([1 if clear_fault else 0] + [0] * 7)


def encode_set_zero(motor_id: int) -> Tuple[int, bytes]:
    return build_ext_id(Comm.SET_ZERO, 0, motor_id), bytes([1] + [0] * 7)


def encode_set_can_id(motor_id: int, new_id: int) -> Tuple[int, bytes]:
    """把电机 ID 改为 new_id（新 ID 放在扩展 ID 的 data2 段）。"""
    return build_ext_id(Comm.SET_CAN_ID, new_id & 0xFF, motor_id), bytes([0] * 8)


def encode_write_param_u8(motor_id: int, index: int, value: int) -> Tuple[int, bytes]:
    """Type 18 写 u8 参数。索引与值都是小端（手册 P63 示例 memcpy 直拷）。"""
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index & 0xFFFF)
    data[4] = value & 0xFF
    return build_ext_id(Comm.WRITE_PARAM, 0, motor_id), bytes(data)


def encode_write_param_u32(motor_id: int, index: int, value: int) -> Tuple[int, bytes]:
    """Type 18 写 u32 参数：索引小端，值 uint32 小端（0x7028 CAN_TIMEOUT 用：1 tick = 50 µs，20000 tick = 1 s，0 = 禁用）。"""
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index & 0xFFFF)
    data[4:8] = struct.pack("<I", int(value) & 0xFFFFFFFF)
    return build_ext_id(Comm.WRITE_PARAM, 0, motor_id), bytes(data)


def encode_write_param_f32(motor_id: int, index: int, value: float) -> Tuple[int, bytes]:
    """Type 18 写 float 参数。索引小端，值 float 小端（手册 P64 示例）。"""
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index & 0xFFFF)
    data[4:8] = struct.pack("<f", float(value))
    return build_ext_id(Comm.WRITE_PARAM, 0, motor_id), bytes(data)


def encode_read_param(motor_id: int, index: int) -> Tuple[int, bytes]:
    """Type 17 读参数。索引小端。"""
    data = bytearray(8)
    data[0:2] = struct.pack("<H", index & 0xFFFF)
    return build_ext_id(Comm.READ_PARAM, 0, motor_id), bytes(data)


def parse_param_value(data: bytes):
    """解析 Type 17 回读：index(小端 u16) | 0,0 | 值(4 字节小端)。返回 (index, raw_bytes)。"""
    if len(data) < 4:
        return None, b""
    index = struct.unpack("<H", data[:2])[0]
    return index, bytes(data[4:8])


# ------------------------------------------- 故障 / 保存 / 波特率 / 版本
@dataclass
class FaultFrame:
    motor_id: int
    mode: int
    fault_type: int
    fault_bits: int
    warning_bits: int


def decode_fault(ext_id: int, data: bytes) -> FaultFrame:
    """解析 Type 21 故障帧：32 位故障位 + 32 位警告位（大端，待真机核对）。"""
    if len(data) != DLC:
        raise ValueError("故障帧必须 8 字节")
    fault, warn = struct.unpack(">II", data)
    return FaultFrame(
        motor_id=ext_id & 0xFF,
        mode=(ext_id >> 22) & 0x03,
        fault_type=(ext_id >> 16) & 0x3F,
        fault_bits=fault,
        warning_bits=warn,
    )


def encode_save_param(motor_id: int, slot: int = 1) -> Tuple[int, bytes]:
    """Type 22：把参数写入 Flash（Type 18 断电即丢，要靠它保存）。slot 1..8。"""
    return build_ext_id(Comm.SAVE_PARAM, 0, motor_id), bytes([slot or 1] + [0] * 7)


def encode_set_baudrate(motor_id: int, index: int) -> Tuple[int, bytes]:
    """Type 23：改波特率。1=1M 2=500K 3=250K 4=125K，改完立即生效。"""
    return build_ext_id(Comm.SET_BAUDRATE, 0, motor_id), bytes([index] + [0] * 7)


def encode_read_version(motor_id: int) -> Tuple[int, bytes]:
    """Type 4 特例：Byte1 = 0xC4 进入参数模式并读版本。"""
    return build_ext_id(Comm.STOP, 0, motor_id), bytes([0, 0xC4] + [0] * 6)


def decode_version(data: bytes) -> int:
    """版本响应：Byte2 = 0x56，Byte3..6 = 版本号（大端）。"""
    if len(data) != DLC:
        raise ValueError("版本帧必须 8 字节")
    return struct.unpack(">I", data[3:7])[0]
