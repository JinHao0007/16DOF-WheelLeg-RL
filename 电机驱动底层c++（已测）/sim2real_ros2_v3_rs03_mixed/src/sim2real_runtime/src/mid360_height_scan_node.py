#!/usr/bin/env python3
"""Standalone Livox Mid-360 PointCloud2 -> U-346-Load-v3 273-dim height_scan node.

Converts standard ROS2 `sensor_msgs/msg/PointCloud2` (from `livox_ros_driver2`
`/livox/lidar` or FAST-LIO2 `/cloud_registered_body`) into the exact 13x21 @ 8cm
yaw-aligned local terrain height scan defined in `perception/frame.py`:

  - Layout ID: hscan13x21x0.08+yaw+clip1+v1
  - ROWS = 13 (y in [-0.50, +0.46], step 0.08 m)
  - COLS = 21 (x in [-0.80, +0.80], step 0.08 m)
  - Flat index = row * 21 + col (x contiguous, 273 floats)
  - Value = clip(z_base - z_ground, -1.0, 1.0)
      (positive = ground below base; higher obstacle = smaller height)
  - Publishes `std_msgs/msg/Float32MultiArray` at 10 Hz to `/perception/height_scan`.
"""

from __future__ import annotations

from collections import deque
import math
import struct
import time
from typing import Deque, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Float32MultiArray
from sim2real_interfaces.msg import RuntimeState

ROWS = 13
COLS = 21
OBS_DIM = ROWS * COLS  # 273
RESOLUTION_M = 0.08
X_MIN = -0.80
Y_MIN = -0.50
CLIP_MIN = -1.0
CLIP_MAX = 1.0


def rotation_matrix_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )


def level_rotation_from_projected_gravity(g_body: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation R_level_from_body that aligns body gravity to [0, 0, -1] without changing yaw."""
    gn = float(np.linalg.norm(g_body))
    if not math.isfinite(gn) or gn < 1.0e-3:
        return np.eye(3, dtype=np.float32)
    g = g_body / gn
    # For body frame where gravity at level stance is (0, 0, -1):
    # roll = atan2(-g_y, -g_z), pitch = atan2(g_x, sqrt(g_y^2 + g_z^2))
    roll = math.atan2(float(-g[1]), float(-g[2]))
    pitch = math.atan2(float(g[0]), math.hypot(float(g[1]), float(g[2])))
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    return (ry @ rx).astype(np.float32)


def extract_xyz_from_pointcloud2(msg: PointCloud2) -> np.ndarray:
    """Fast vectorized extraction of float32 (N, 3) xyz from PointCloud2."""
    offsets = {}
    for field in msg.fields:
        if field.name in ("x", "y", "z") and field.datatype == PointField.FLOAT32:
            offsets[field.name] = field.offset
    if len(offsets) != 3 or msg.point_step < 12:
        return np.empty((0, 3), dtype=np.float32)

    n_pts = int(msg.width) * int(msg.height)
    if n_pts <= 0 or len(msg.data) < n_pts * msg.point_step:
        return np.empty((0, 3), dtype=np.float32)

    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": msg.point_step,
        }
    )
    arr = np.frombuffer(msg.data, dtype=dtype, count=n_pts)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    return xyz[finite]


class Mid360HeightScanNode(Node):
    def __init__(self) -> None:
        super().__init__("sim2real_mid360_height_scan_node")

        self.lidar_topic = self.declare_parameter("lidar_topic", "/livox/lidar").value
        self.state_topic = self.declare_parameter("state_topic", "/runtime/state").value
        self.output_topic = self.declare_parameter("height_scan_topic", "/perception/height_scan").value
        self.publish_hz = float(self.declare_parameter("publish_hz", 10.0).value)

        ext_xyz = self.declare_parameter("lidar_extrinsic_xyz", [0.0, 0.0, 0.15]).value
        ext_rpy = self.declare_parameter("lidar_extrinsic_rpy_deg", [0.0, 0.0, 0.0]).value
        self.t_base_lidar = np.array(ext_xyz[:3], dtype=np.float32)
        self.r_base_lidar = rotation_matrix_from_rpy_deg(
            float(ext_rpy[0]), float(ext_rpy[1]), float(ext_rpy[2])
        )

        self.accumulation_window_s = float(self.declare_parameter("accumulation_window_s", 0.30).value)
        self.nominal_base_height_m = float(self.declare_parameter("nominal_base_height_m", 0.3362).value)
        self.use_flat_fallback_for_empty = bool(
            self.declare_parameter("use_flat_fallback_for_empty", True).value
        )
        self.hole_fill_passes = int(self.declare_parameter("hole_fill_passes", 1).value)
        self.min_range_m = float(self.declare_parameter("min_range_m", 0.12).value)
        self.max_range_m = float(self.declare_parameter("max_range_m", 2.50).value)

        self.self_x_min = float(self.declare_parameter("self_filter_x_min", -0.35).value)
        self.self_x_max = float(self.declare_parameter("self_filter_x_max", 0.35).value)
        self.self_y_min = float(self.declare_parameter("self_filter_y_min", -0.25).value)
        self.self_y_max = float(self.declare_parameter("self_filter_y_max", 0.25).value)
        self.self_z_min = float(self.declare_parameter("self_filter_z_min", -0.40).value)
        self.self_z_max = float(self.declare_parameter("self_filter_z_max", 0.25).value)

        self.projected_gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.cloud_ring: Deque[Tuple[float, np.ndarray]] = deque(maxlen=40)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.lidar_sub = self.create_subscription(
            PointCloud2, self.lidar_topic, self.on_lidar, sensor_qos
        )
        self.state_sub = self.create_subscription(
            RuntimeState, self.state_topic, self.on_state, 10
        )
        self.pub = self.create_publisher(Float32MultiArray, self.output_topic, 10)

        period_s = 1.0 / max(1.0, self.publish_hz)
        self.timer = self.create_timer(period_s, self.on_timer)
        self.get_logger().info(
            f"Mid-360 height_scan node started: lidar={self.lidar_topic} -> {self.output_topic} "
            f"({ROWS}x{COLS}@{RESOLUTION_M}m, window={self.accumulation_window_s}s)"
        )

    def on_state(self, msg: RuntimeState) -> None:
        g = np.array(msg.projected_gravity, dtype=np.float32)
        if np.isfinite(g).all() and float(np.linalg.norm(g)) > 1.0e-3:
            self.projected_gravity = g

    def on_lidar(self, msg: PointCloud2) -> None:
        xyz_lidar = extract_xyz_from_pointcloud2(msg)
        if xyz_lidar.shape[0] == 0:
            return

        # Range filter in lidar frame
        r2 = np.sum(xyz_lidar * xyz_lidar, axis=1)
        keep_r = (r2 >= self.min_range_m * self.min_range_m) & (
            r2 <= self.max_range_m * self.max_range_m
        )
        xyz_lidar = xyz_lidar[keep_r]
        if xyz_lidar.shape[0] == 0:
            return

        # Transform lidar -> base_link
        xyz_base = (xyz_lidar @ self.r_base_lidar.T) + self.t_base_lidar

        # Exclude robot chassis self-hits
        in_self = (
            (xyz_base[:, 0] >= self.self_x_min)
            & (xyz_base[:, 0] <= self.self_x_max)
            & (xyz_base[:, 1] >= self.self_y_min)
            & (xyz_base[:, 1] <= self.self_y_max)
            & (xyz_base[:, 2] >= self.self_z_min)
            & (xyz_base[:, 2] <= self.self_z_max)
        )
        xyz_base = xyz_base[~in_self]
        if xyz_base.shape[0] == 0:
            return

        # De-tilt into yaw-aligned base_link frame
        r_level = level_rotation_from_projected_gravity(self.projected_gravity)
        xyz_leveled = xyz_base @ r_level.T

        self.cloud_ring.append((time.monotonic(), xyz_leveled))

    def on_timer(self) -> None:
        now = time.monotonic()
        while self.cloud_ring and (now - self.cloud_ring[0][0]) > self.accumulation_window_s:
            self.cloud_ring.popleft()

        default_cell = (
            float(np.clip(self.nominal_base_height_m, CLIP_MIN, CLIP_MAX))
            if self.use_flat_fallback_for_empty
            else CLIP_MAX
        )

        if not self.cloud_ring:
            grid = np.full((ROWS, COLS), default_cell, dtype=np.float32)
            self._publish_grid(grid)
            return

        pts = np.concatenate([chunk for _, chunk in self.cloud_ring], axis=0)
        cols = np.rint((pts[:, 0] - X_MIN) / RESOLUTION_M).astype(np.int32)
        rows = np.rint((pts[:, 1] - Y_MIN) / RESOLUTION_M).astype(np.int32)
        valid_idx = (rows >= 0) & (rows < ROWS) & (cols >= 0) & (cols < COLS)
        if not np.any(valid_idx):
            grid = np.full((ROWS, COLS), default_cell, dtype=np.float32)
            self._publish_grid(grid)
            return

        rows = rows[valid_idx]
        cols = cols[valid_idx]
        # height = z_base - z_ground = -z_leveled (positive when ground is below base)
        heights = -pts[valid_idx, 2]

        grid = np.full((ROWS, COLS), np.inf, dtype=np.float32)
        # Take minimum height (= highest obstacle/ground surface) per cell
        np.minimum.at(grid, (rows, cols), heights)
        valid_mask = np.isfinite(grid)

        # Optional 3x3 neighbor hole fill for sparse Mid-360 blind spots
        for _ in range(max(0, self.hole_fill_passes)):
            if valid_mask.all():
                break
            next_grid = grid.copy()
            next_valid = valid_mask.copy()
            for r in range(ROWS):
                r0, r1 = max(0, r - 1), min(ROWS, r + 2)
                for c in range(COLS):
                    if valid_mask[r, c]:
                        continue
                    c0, c1 = max(0, c - 1), min(COLS, c + 2)
                    patch_v = valid_mask[r0:r1, c0:c1]
                    if np.any(patch_v):
                        next_grid[r, c] = float(np.median(grid[r0:r1, c0:c1][patch_v]))
                        next_valid[r, c] = True
            grid = next_grid
            valid_mask = next_valid

        grid = np.where(valid_mask, grid, default_cell).astype(np.float32)
        grid = np.clip(grid, CLIP_MIN, CLIP_MAX)
        self._publish_grid(grid)

    def _publish_grid(self, grid: np.ndarray) -> None:
        msg = Float32MultiArray()
        # Flatten row-major: index = row * 21 + col (x contiguous)
        msg.data = grid.reshape(OBS_DIM).tolist()
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Mid360HeightScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
