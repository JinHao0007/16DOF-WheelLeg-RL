"""假电机：在任意 ICanTransport 上模拟若干台 RS03。

用途：没有真机时验证「ID 组装 → MIT 编码 → 总线 → 反馈解析」整条链路。
行为刻意做得很简单（一阶趋近 + 速度反馈），只保证量纲正确、能看出方向对错，
不追求物理真实性（那属于 MuJoCo 的活）。
"""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Union

import struct

from rs03_frame import (
    Comm,
    Feedback,
    Limits,
    RS03,
    build_ext_id,
    encode_half,
    parse_ext_id,
)
from transport.base import CanFrame, ICanTransport


class FakeMotor:
    def __init__(
        self,
        motor_id: int,
        limits: Limits = RS03,
        pos: float = 0.0,
        kp: float = 50.0,
        kd: float = 1.5,
        inertia: float = 0.02,
        friction: float = 0.05,
        noise: float = 0.0,
    ) -> None:
        self.motor_id = motor_id
        self.limits = limits
        self.pos = pos
        self.vel = 0.0
        self.tau_cmd = 0.0
        self.kp_cmd = 0.0
        self.kd_cmd = 0.0
        self.pos_cmd = pos
        self.vel_cmd = 0.0
        self.enabled = False
        self.kp = kp
        self.kd = kd
        self.inertia = inertia
        self.friction = friction
        self.noise = noise
        self.feedback_count = 0
        self.replies: List[CanFrame] = []   # 参数回读应答（由 FakeBus 发出）

    # 接收一帧指令
    def on_frame(self, ext_id: int, data: bytes) -> bool:
        comm, data2, mid = parse_ext_id(ext_id)
        if mid != self.motor_id:
            return False
        if comm == Comm.ENABLE:
            self.enabled = bool(data[0])
        elif comm == Comm.STOP:
            self.enabled = False
            self.pos_cmd = self.pos
            self.vel_cmd = 0.0
        elif comm == Comm.READ_PARAM:
            # Type 17：索引小端，应答 index|0,0|值（第 3 轮：回环要能验电压门禁）
            idx = struct.unpack("<H", data[0:2])[0]
            self.replies.append(CanFrame(
                build_ext_id(Comm.FEEDBACK, 0, self.motor_id),
                struct.pack("<H", idx) + b"\x00\x00" + self._param_bytes(idx),
            ))
            return True
        elif comm == Comm.OPERATION_CONTROL:
            pos_u, vel_u, kp_u, kd_u = struct.unpack(">HHHH", data)
            self.pos_cmd = (pos_u / 32767.0 - 1.0) * self.limits.pos
            self.vel_cmd = (vel_u / 32767.0 - 1.0) * self.limits.vel
            self.kp_cmd = kp_u / 65535.0 * self.limits.kp
            self.kd_cmd = kd_u / 65535.0 * self.limits.kd
            self.tau_cmd = (data2 / 32767.0 - 1.0) * self.limits.torque
            return True
        return True

    def _param_bytes(self, index: int) -> bytes:
        """回环假电机的参数值：母线电压按 22.4 V（6S），CAN_TIMEOUT 回 0。"""
        if index == 0x701C:
            return struct.pack("<f", 22.4)
        if index == 0x7028:
            return struct.pack("<I", 0)
        return struct.pack("<f", 0.0)

    # 一步物理（一阶趋近，可看出方向）
    def step(self, dt: float) -> None:
        if not self.enabled:
            self.vel *= (1.0 - min(1.0, 10.0 * dt))
            self.pos += self.vel * dt
            return
        tau = (
            self.kp_cmd * (self.pos_cmd - self.pos)
            + self.kd_cmd * (self.vel_cmd - self.vel)
            + self.tau_cmd
            - self.friction * self.vel
        )
        acc = tau / max(self.inertia, 1e-4)
        self.vel += acc * dt
        self.pos += self.vel * dt
        # 限位（对应手册 ±4π）
        self.pos = max(-self.limits.pos, min(self.limits.pos, self.pos))

    def feedback_frame(self) -> CanFrame:
        self.feedback_count += 1
        noise = random.uniform(-self.noise, self.noise) if self.noise else 0.0
        data = struct.pack(
            ">HHHH",
            encode_half(self.pos + noise, self.limits.pos),
            encode_half(self.vel, self.limits.vel),
            encode_half(self.tau_cmd, self.limits.torque),
            int(max(0.0, 25.0 + 5.0 * math.sin(self.pos)) * 10) & 0xFFFF,
        )
        ext_id = build_ext_id(Comm.FEEDBACK, 0, self.motor_id)
        return CanFrame(ext_id, data)


class FakeBus:
    """把 FakeMotor 挂在任意传输上，模拟 16 台电机。"""

    def __init__(
        self,
        transport: ICanTransport,
        motor_ids: List[int],
        limits: Union[Limits, List[Limits]] = RS03,
        dt: float = 0.005,  # 固定 200 Hz 仿真步长：回环确定性，且 kp=60 的显式欧拉不发散
    ) -> None:
        self.transport = transport
        # 混装时允许逐台给量程：单张表 = 全部同型；16 张表 = 按型号选
        if isinstance(limits, Limits):
            per_motor = [limits] * len(motor_ids)
        else:
            per_motor = list(limits)
            if len(per_motor) != len(motor_ids):
                raise ValueError("limits 列表必须与 motor_ids 等长")
        self.limits = limits
        self.dt = dt
        self.motors: Dict[int, FakeMotor] = {
            mid: FakeMotor(mid, per_motor[k]) for k, mid in enumerate(motor_ids)
        }
        self._last = time.monotonic()
        self.frames_in = 0
        self.frames_out = 0

    def pump(self) -> int:
        """收所有待处理指令 → 积分一步 → 每台电机的反馈放回去。返回处理帧数。"""
        # 第 4 轮：固定步长。原来用墙钟 dt，快循环下仿真时间几乎不前进，回环不可复现。
        dt = self.dt
        self._last = time.monotonic()
        n = 0
        stepped = False
        for frame in self.transport.recv():
            self.frames_in += 1
            for motor in self.motors.values():
                if motor.on_frame(frame.ext_id, frame.data):
                    n += 1
                    break
            comm, _, _ = parse_ext_id(frame.ext_id)
            if comm == Comm.OPERATION_CONTROL:
                stepped = True
        if stepped:
            # P2（第 4 轮）：一帧 pump 只积分一次；原来 16 帧 OP 每帧都 step，物理快 16 倍
            for motor in self.motors.values():
                motor.step(dt)
        for motor in self.motors.values():
            for reply in motor.replies:
                self.transport.send(reply)
                self.frames_out += 1
            motor.replies.clear()
            self.transport.send(motor.feedback_frame())
            self.frames_out += 1
        return n

    def snapshot(self) -> List[Feedback]:
        out = []
        for motor in self.motors.values():
            out.append(
                Feedback(
                    motor_id=motor.motor_id,
                    pos=motor.pos,
                    vel=motor.vel,
                    torque=motor.tau_cmd,
                    temperature=25.0,
                )
            )
        return out
