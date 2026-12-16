"""SBUS 遥控接收机串口读取（移植自仓库二 zeitvex/RC_WheelLeg）。

原实现：05_software/real/sim2real_ros2_v3/src/sim2real_runtime/src/remote_uart_node.py
        （类 SbusUartReceiver / RemoteControlState）

移植时保留：
  * 25 字节帧、起始 0x0F、100000 波特率、8 数据位 / 偶校验 / 2 停止位
  * 通道位域解包顺序（CH1..CH10）
  * 摇杆归一化：中点 1024、满量程 660、死区过滤
  * 帧有效性检查：起始字节、CH1 下限、异常跳变（>800 丢弃）

新增（原实现没有、页面需要）：
  * 连接状态与可读错误：端口不存在 / 没权限 / 被占用 / 打开后无数据 / 失控保护
  * 帧计数与"最后一帧距今多久"，用来判断"连着但没数据"
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

try:
    import serial  # pyserial
except ImportError:  # pragma: no cover - 环境缺依赖时给出提示
    serial = None  # type: ignore

SBUS_FRAME_SIZE = 25
SBUS_START_BYTE = 0x0F
SBUS_END_BYTE = 0x00
SBUS_RC_MID = 1024
SBUS_AXIS_SCALE = 660.0

# 开关三态
SWITCH_LOW = -1
SWITCH_MID = 0
SWITCH_HIGH = 1

# 超过这么久没有新帧就认为"连不上/没信号"
FRAME_TIMEOUT_S = 0.5


@dataclass
class RemoteState:
    """一次轮询后的遥控器状态（页面直接消费这个结构）。"""

    connected: bool = False          # 串口打开且有新帧
    opened: bool = False             # 串口是否打开成功
    port: str = ""
    baudrate: int = 100000
    error: str = ""                  # 具体报错（页面原样显示）
    warning: str = ""
    channels: List[int] = field(default_factory=lambda: [0] * 16)   # 原始 0..2047
    axes: List[int] = field(default_factory=lambda: [0] * 10)       # 归一化 -660..660
    switches: List[int] = field(default_factory=lambda: [SWITCH_MID] * 6)  # CH5..CH10
    failsafe: bool = False
    frame_lost: bool = False
    frames: int = 0
    last_frame_age_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "connected": self.connected,
            "opened": self.opened,
            "port": self.port,
            "baudrate": self.baudrate,
            "error": self.error,
            "warning": self.warning,
            "channels": self.channels,
            "axes": self.axes,
            "switches": self.switches,
            "failsafe": self.failsafe,
            "frame_lost": self.frame_lost,
            "frames": self.frames,
            "last_frame_age_s": round(self.last_frame_age_s, 3),
        }


class SbusRemote:
    """SBUS 串口接收机。open() 失败不抛异常，而是把原因写进 state.error。"""

    def __init__(
        self,
        port: str = "/dev/rc_rc_rx",
        baudrate: int = 100000,
        timeout: float = 0.02,
        axis_deadzone: int = 50,
    ) -> None:
        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.axis_deadzone = int(axis_deadzone)
        self.serial: Optional["serial.Serial"] = None  # type: ignore[name-defined]
        self.buffer = bytearray()
        self.state = RemoteState(port=port, baudrate=self.baudrate)
        self._last_frame_time = 0.0
        self._frames = 0
        self._open_error = ""

    # ------------------------------------------------------------------ 生命周期
    def open(self) -> bool:
        if serial is None:
            self.state.error = "缺少 pyserial：pip install pyserial"
            return False
        if self.serial and self.serial.is_open:
            self.state.opened = True
            return True
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_EVEN,
                stopbits=serial.STOPBITS_TWO,
            )
            self.state.opened = True
            self.state.error = ""
            self.buffer.clear()
            return True
        except FileNotFoundError:
            self.state.opened = False
            self.state.error = "找不到串口 %s（接收机没插 / 设备名不对）" % self.port
        except PermissionError:
            self.state.opened = False
            self.state.error = (
                "没有串口 %s 的读写权限（把当前用户加入 dialout 组："
                "sudo usermod -aG dialout $USER，然后重新登录）" % self.port
            )
        except OSError as exc:
            self.state.opened = False
            msg = str(exc)
            low = msg.lower()
            if ("FileNotFoundError" in msg or "找不到" in msg
                    or "no such file" in low or "cannot find" in low):
                self.state.error = (
                    "找不到串口 %s（接收机没插 / 设备名不对；"
                    "Linux 用 ls /dev/ttyUSB* /dev/ttyACM* 确认实际名字）" % self.port
                )
            elif ("PermissionError" in msg or "拒绝访问" in msg
                  or "access is denied" in low or "permission denied" in low):
                self.state.error = (
                    "没有串口 %s 的读写权限（sudo usermod -aG dialout $USER 后重新登录）"
                    % self.port
                )
            elif "busy" in low or "占用" in msg:
                self.state.error = (
                    "串口 %s 被其它程序占用（关掉 minicom/其它串口工具再试）" % self.port
                )
            else:
                self.state.error = "串口 %s 打不开：%s" % (self.port, exc)
        except Exception as exc:  # noqa: BLE001
            self.state.opened = False
            self.state.error = "串口 %s 打开异常：%s: %s" % (self.port, type(exc).__name__, exc)
        return False

    def close(self) -> None:
        try:
            if self.serial and self.serial.is_open:
                self.serial.close()
        finally:
            self.serial = None
            self.state.opened = False
            self.state.connected = False

    # ------------------------------------------------------------------ 轮询
    def poll(self) -> RemoteState:
        """读串口、解帧，返回最新状态。任何异常都转成 state.error，不抛。"""
        st = self.state
        st.port = self.port
        st.baudrate = self.baudrate

        if serial is None:
            st.error = "缺少 pyserial：pip install pyserial"
            st.connected = False
            return st

        if not self.serial or not self.serial.is_open:
            if not self.open():
                st.connected = False
                return st

        try:
            waiting = self.serial.in_waiting
            if waiting:
                self.buffer.extend(self.serial.read(waiting))
        except Exception as exc:  # noqa: BLE001
            st.connected = False
            st.error = "串口读失败（可能被拔出）：%s: %s" % (type(exc).__name__, exc)
            self.close()
            return st

        # 解析缓冲区里所有完整帧，保留最后一帧的状态
        while len(self.buffer) >= SBUS_FRAME_SIZE:
            start = self.buffer.find(SBUS_START_BYTE)
            if start < 0:
                self.buffer.clear()
                break
            if start > 0:
                del self.buffer[:start]
            if len(self.buffer) < SBUS_FRAME_SIZE:
                break
            frame = bytes(self.buffer[:SBUS_FRAME_SIZE])
            del self.buffer[:SBUS_FRAME_SIZE]
            parsed = self._parse_frame(frame)
            if parsed is not None:
                self.state = parsed
                self.state.port = self.port
                self.state.baudrate = self.baudrate
                self._last_frame_time = time.monotonic()
                self._frames += 1
                self.state.frames = self._frames

        # 状态收尾：判断"连着但没数据" / "接收机在发帧但已进入失控保护"
        age = (time.monotonic() - self._last_frame_time) if self._last_frame_time else 1e9
        self.state.last_frame_age_s = age
        self.state.opened = bool(self.serial and self.serial.is_open)
        has_frame = age < FRAME_TIMEOUT_S
        # failsafe 帧不算"已连接"：发射机已经断开，接收机只是在重复失控保护帧
        self.state.connected = bool(has_frame and not self.state.failsafe)
        if self.state.failsafe:
            self.state.error = (
                "接收机进入失控保护（failsafe）：发射机可能已关机 / 超出范围 / 未对码 / 电量不足；"
                "接收机还在出帧，但已不是你的遥控指令"
            )
        elif not has_frame:
            self.state.error = (
                "串口已打开，但 %.1f 秒内没收到任何 SBUS 帧。"
                "检查：接收机是否通电/对码、信号线是否接到 SBUS 口、波特率 100000、"
                "发射机是否开机" % FRAME_TIMEOUT_S
            )
        else:
            self.state.error = ""
        return self.state

    # ------------------------------------------------------------------ 解帧
    def _parse_frame(self, frame: bytes) -> Optional[RemoteState]:
        if len(frame) != SBUS_FRAME_SIZE or frame[0] != SBUS_START_BYTE:
            return None

        channels = [0] * 16
        channels[0] = (frame[1] | (frame[2] << 8)) & 0x07FF
        channels[1] = ((frame[2] >> 3) | (frame[3] << 5)) & 0x07FF
        channels[2] = ((frame[3] >> 6) | (frame[4] << 2) | (frame[5] << 10)) & 0x07FF
        channels[3] = ((frame[5] >> 1) | (frame[6] << 7)) & 0x07FF
        channels[4] = ((frame[6] >> 4) | (frame[7] << 4)) & 0x07FF
        channels[5] = ((frame[7] >> 7) | (frame[8] << 1) | (frame[9] << 9)) & 0x07FF
        channels[6] = ((frame[9] >> 2) | (frame[10] << 6)) & 0x07FF
        channels[7] = ((frame[10] >> 5) | (frame[11] << 3)) & 0x07FF
        channels[8] = (frame[12] | (frame[13] << 8)) & 0x07FF
        channels[9] = ((frame[13] >> 3) | (frame[14] << 5)) & 0x07FF

        # 原实现的有效性门槛：CH1 太小说明不是有效数据
        if channels[0] < 100:
            return None

        # SBUS 第 24 字节：bit2 = failsafe，bit3 = frame lost
        flags = frame[23] if len(frame) > 23 else 0
        failsafe = bool(flags & 0x04)
        frame_lost = bool(flags & 0x08)

        # 原实现：任一通道绝对值 >800（归一化后）说明信号异常，丢弃
        axes1 = self._normalize_axis(channels[0])
        axes2 = self._normalize_axis(channels[1])
        axes3 = self._normalize_axis(channels[3])
        axes4 = self._normalize_axis(channels[2])
        if any(abs(v) > 800 for v in (axes1, axes2, axes3, axes4)):
            return None

        axes = [axes1, axes2, axes3, axes4] + [self._normalize_axis(channels[i]) for i in (4, 5, 6, 7, 8, 9)]

        return RemoteState(
            connected=True,
            opened=True,
            port=self.port,
            baudrate=self.baudrate,
            error="",
            warning=("接收机进入失控保护（failsafe）：检查发射机是否开机/对码/电量"
                     if failsafe else ""),
            channels=channels,
            axes=axes,
            switches=[self._decode_switch(channels[i]) for i in (4, 5, 6, 7, 8, 9)],
            failsafe=failsafe,
            frame_lost=frame_lost,
            frames=self._frames,
            last_frame_age_s=0.0,
        )

    def _normalize_axis(self, value: int) -> int:
        mapped = int(round((value - SBUS_RC_MID) * SBUS_AXIS_SCALE / 800.0))
        return 0 if abs(mapped) <= self.axis_deadzone else mapped

    @staticmethod
    def _decode_switch(value: int) -> int:
        if value < 500:
            return SWITCH_LOW
        if value > 1500:
            return SWITCH_HIGH
        return SWITCH_MID