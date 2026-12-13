"""CSV 日志：把每一帧的「看进去的 / 想出来的 / 发出去的 / 回来的」都落盘。

为什么每帧都要记全：
  现场只有一次机会复现。狗倒了以后，能回答"为什么"的只有表里的列——
  是观测歪了（gravity）、模型饱和了（action）、还是关节跟不动（target-pos）、
  还是力矩顶满（torque）、还是过热（temperature）。

格式：一行一帧，表头自带，可直接用 pandas / Excel 打开。
"""

from __future__ import annotations

import csv
import os
import time
from typing import Dict, List, Optional

OBS_PREVIEW = 6  # 观测只存前 6 维 + 统计量，避免 346 列


def _seg(prefix: str, count: int) -> List[str]:
    return ["%s%d" % (prefix, i) for i in range(count)]


HEADER: List[str] = (
    ["stamp", "step", "phase", "kp_leg", "safety", "cmd_vx", "cmd_vy", "cmd_yaw"]
    + ["grav_x", "grav_y", "grav_z"]
    + ["gyro_x", "gyro_y", "gyro_z"]
    + _seg("act", 16)
    + _seg("tgt_pos", 12)
    + _seg("tgt_vel", 4)
    + _seg("pos", 16)
    + _seg("vel", 16)
    + _seg("tau", 16)
    + _seg("temp", 16)
    + ["obs_max", "obs_mean"]
)


class CsvLogger:
    def __init__(self, path: str, flush_every: int = 25) -> None:
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(HEADER)
        self._flush_every = flush_every
        self._n = 0

    def log(self, row: Dict[str, object]) -> None:
        self._writer.writerow([row.get(k, "") for k in HEADER])
        self._n += 1
        if self._n % self._flush_every == 0:
            self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass

    def summary(self) -> str:
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        return "日志 %s（%d 行，%.1f KB）" % (self.path, self._n, size / 1024.0)


def make_row(
    result,
    reading,
    state,
    command: List[float],
    kp_leg: float,
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "stamp": "%.4f" % time.time(),
        "step": result.index,
        "phase": result.phase,
        "kp_leg": "%.2f" % kp_leg,
        "safety": result.safety or "",
        "cmd_vx": "%.3f" % command[0],
        "cmd_vy": "%.3f" % command[1],
        "cmd_yaw": "%.3f" % command[2],
        "grav_x": "%.3f" % state.projected_gravity[0],
        "grav_y": "%.3f" % state.projected_gravity[1],
        "grav_z": "%.4f" % state.projected_gravity[2],
        "gyro_x": "%.3f" % state.gyro[0],
        "gyro_y": "%.3f" % state.gyro[1],
        "gyro_z": "%.3f" % state.gyro[2],
        "obs_max": "%.3f" % result.obs_max,
        "obs_mean": "%.3f" % getattr(result, "obs_mean", 0.0),
    }
    for i, v in enumerate(result.action):
        row["act%d" % i] = "%.4f" % v
    for i in range(12):
        row["tgt_pos%d" % i] = "%.4f" % result.target_pos[i]
    for i in range(4):
        row["tgt_vel%d" % i] = "%.4f" % result.target_vel[12 + i]
    for i in range(16):
        row["pos%d" % i] = "%.4f" % reading.pos[i]
        row["vel%d" % i] = "%.3f" % reading.vel[i]
        row["tau%d" % i] = "%.2f" % reading.torque[i]
        row["temp%d" % i] = "%.1f" % reading.temperature[i]
    return row
