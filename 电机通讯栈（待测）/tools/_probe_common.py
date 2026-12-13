"""测量脚本共用件：开总线、发 MIT、等反馈、限幅保护。

设计约束：
  * 只依赖 can_io/python 的 rs03_frame + transport，不依赖 ROS、不依赖 numpy；
  * 任何一次动作都有上限（角度 ≤ 0.15 rad、Kp ≤ 10），写错参数也不会飞车；
  * 回环模式下自动挂假电机，便于在没有真机时验证脚本本身。
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CAN_IO = os.path.join(os.path.dirname(HERE), "can_io", "python")
if CAN_IO not in sys.path:
    sys.path.insert(0, CAN_IO)

from rs03_frame import (  # noqa: E402
    Comm,
    Feedback,
    Limits,
    RS03,
    encode_enable,
    encode_mit,
    encode_set_zero,
    encode_stop,
    decode_feedback,
    parse_ext_id,
)
from transport import CanFrame, make_pair, open_transport  # noqa: E402

try:  # Windows 控制台统一 UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

MAX_STEP = 0.15   # 单次目标角最大步长（rad）
MAX_KP = 10.0     # 标定用增益上限，保护机械
MAX_KD = 5.0


def clamp_step(delta: float) -> float:
    return max(-MAX_STEP, min(MAX_STEP, delta))


class Bench:
    """一台电机（或一条总线）的操作手柄。"""

    def __init__(
        self,
        bus,
        limits: Limits = RS03,
        limits_by_id: Optional[Dict[int, Limits]] = None,
    ) -> None:
        self.bus = bus
        self.limits = limits
        # 混装（RS03 腿 + RS02 轮）时逐台给量程；缺省回落到 self.limits
        self.limits_by_id: Dict[int, Limits] = dict(limits_by_id or {})
        self._last: Dict[int, Feedback] = {}
        self._seq: Dict[int, int] = {}
        self._fake = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _limits(self, motor_id: int) -> Limits:
        return self.limits_by_id.get(motor_id, self.limits)

    # ---------------------------------------------------------------- 总线
    def attach_fake(self, fake) -> None:
        self._fake = fake

    def start_pump(self) -> None:
        def loop() -> None:
            while not self._stop.is_set():
                self.pump(0.01)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def pump(self, seconds: float) -> int:
        """收帧 accumulated 到 self._last；回环时顺便推进假电机。"""
        got = 0
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self._fake is not None:
                self._fake.pump()
            frames = self.bus.recv()
            for f in frames:
                comm, _, mid = parse_ext_id(f.ext_id)
                if comm == Comm.FEEDBACK:
                    self._last[mid] = decode_feedback(f.ext_id, f.data, self._limits(mid))
                    self._seq[mid] = self._seq.get(mid, 0) + 1
                    got += 1
            time.sleep(0.003)
        return got

    # ---------------------------------------------------------------- 发送
    def send(self, pair: Tuple[int, bytes]) -> bool:
        ext_id, data = pair
        return self.bus.send(CanFrame(ext_id, data))

    def enable(self, motor_id: int) -> bool:
        return self.send(encode_enable(motor_id))

    def stop(self, motor_id: int) -> bool:
        return self.send(encode_stop(motor_id))

    def set_zero(self, motor_id: int) -> bool:
        return self.send(encode_set_zero(motor_id))

    def mit(
        self,
        motor_id: int,
        pos: float = 0.0,
        kp: float = 0.0,
        kd: float = 0.0,
        vel: float = 0.0,
        tau: float = 0.0,
    ) -> bool:
        kp = max(0.0, min(MAX_KP, kp))
        kd = max(0.0, min(MAX_KD, kd))
        return self.send(encode_mit(pos, vel, kp, kd, tau, motor_id=motor_id, limits=self._limits(motor_id)))

    # ---------------------------------------------------------------- 读反馈
    def last(self, motor_id: int) -> Optional[Feedback]:
        return self._last.get(motor_id)

    def seq(self, motor_id: int) -> int:
        return self._seq.get(motor_id, 0)

    def wait_feedback(
        self,
        motor_id: int,
        timeout_ms: int = 200,
        kp: float = 0.0,
        kd: float = 0.0,
        pos: float = 0.0,
    ) -> Optional[Feedback]:
        """边发零力矩帧边等新反馈（RS03 是"收到帧才回帧"）。"""
        start_seq = self.seq(motor_id)
        end = time.monotonic() + timeout_ms / 1000.0
        while time.monotonic() < end:
            self.mit(motor_id, pos, kp=kp, kd=kd)
            self.pump(0.02)
            if self.seq(motor_id) > start_seq:
                return self.last(motor_id)
        return self.last(motor_id)

    def hold(self, motor_id: int, pos: float, kp: float, kd: float, seconds: float) -> None:
        """以 100 Hz 保持目标，期间持续收反馈。"""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.mit(motor_id, pos, kp=kp, kd=kd)
            self.pump(0.01)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        try:
            self.bus.close()
        except Exception:  # noqa: BLE001
            pass


def open_bench(
    spec: str,
    fake_ids: Optional[List[int]] = None,
    limits: Limits = RS03,
    limits_by_id: Optional[Dict[int, Limits]] = None,
    start_pump: bool = True,
) -> Bench:
    """打开总线。loopback 会自动挂上假电机。

    limits_by_id : 混装时逐台量程（RS03 腿 / RS02 轮），缺省回落到 limits。
    start_pump   : loopback 下是否起后台泵线程。leg_bench 这类自己按节拍
                   pump 的脚本要传 False，避免两个线程抢同一路 recv。
    """
    if spec.startswith("loopback"):
        app, dev = make_pair()
        app.open()
        dev.open()
        from fake_motors import FakeBus

        ids = fake_ids or [1]
        # 量程要逐台透传给假电机：否则 --model rs-02 在回环里等于没设
        per_motor = [
            (limits_by_id or {}).get(mid, limits) for mid in ids
        ]
        fake = FakeBus(dev, ids, per_motor)
        bench = Bench(app, limits, limits_by_id=limits_by_id)
        bench.attach_fake(fake)
        if start_pump:
            bench.start_pump()
        return bench

    bus = open_transport(spec)
    bus.open()
    return Bench(bus, limits, limits_by_id=limits_by_id)


def parse_ids(text: str) -> List[int]:
    """'1-16' / '1,3,5' / '1-4,7' → [1..16] / [1,3,5] / [1,2,3,4,7]"""
    ids: List[int] = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    return ids


def fmt_fb(fb: Optional[Feedback]) -> str:
    if fb is None:
        return "无反馈"
    return "pos=%+.3f vel=%+.2f tau=%+.2f T=%.0f°C" % (
        fb.pos,
        fb.vel,
        fb.torque,
        fb.temperature,
    )


def install_stop_handler(bench: "Bench", ids: List[int]) -> None:
    """Ctrl+C / SIGTERM 时先给所有已测电机发停止帧，再退出（象限 III-5）。

    直接抛 KeyboardInterrupt，让各脚本自己的 except 分支继续处理。
    """

    def _handler(signum, frame):  # noqa: ARG001
        try:
            for mid in ids:
                bench.stop(mid)
        finally:
            raise KeyboardInterrupt()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass


def yaml_motor_patch(rows: List[Dict], indent: str = "  ", model: str = "rs-03") -> List[str]:
    """把探针结果转成可直接粘进 calibration.yaml 的 motors 片段。

    model 必须写进片段：缺字段加载器会拒绝（缺省按 RS03 会让 RS02 轮算错量程）。
    """
    lines: List[str] = []
    for r in rows:
        lines.append(
            "%s- { joint: %-9s, bus: %-5s, id: %3d, dir: %+d, zero_offset: %s, "
            "is_wheel: %s, model: %s, verified: false }"
            % (
                indent,
                r["joint"],
                r["bus"],
                r["id"],
                r["dir"],
                ("%.4f" % r["zero_offset"]) if r.get("zero_offset") is not None else "0.0",
                "true " if r.get("is_wheel") else "false",
                r.get("model", model),
            )
        )
    return lines
