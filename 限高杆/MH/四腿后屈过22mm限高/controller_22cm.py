"""Portable closed-loop controller & 80 cm x 80 cm x 22 cm frame scene builder for 16DOG-URDF-2."""
from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

LEGS = ("FR", "FL", "RR", "RL")
LEG_PARTS = ("hip", "thigh", "calf")
LEG_JOINTS = tuple(f"{leg}_{part}_joint" for leg in LEGS for part in LEG_PARTS)
WHEEL_JOINTS = tuple(f"{leg}_wheel_joint" for leg in LEGS)
CONTROL_JOINTS = LEG_JOINTS + WHEEL_JOINTS

# Standard standing zero: all 4 knees backward (0 / +40 / -62 deg)
STAND_KEY = "stand_40_62"
STAND_LEGS = np.array([0.0, math.radians(40.0), math.radians(-62.0)] * 4, dtype=np.float64)

# Low-clearance 22 cm pose: all 4 knees backward + hips abducted outward
# FR/FL: (-33, +72, -141) deg, RR/RL: (-31, +71, -137) deg
LOW22_POSE_DEG = {
    "FR": (-33.0, 72.0, -141.0),
    "FL": (33.0, 72.0, -141.0),
    "RR": (-31.0, 71.0, -137.0),
    "RL": (31.0, 71.0, -137.0),
}
LOW22_LEGS = np.array(
    [math.radians(a) for leg in LEGS for a in LOW22_POSE_DEG[leg]],
    dtype=np.float64,
)

WHEEL_RADIUS = 0.08394
L1_THIGH = 0.20
L2_CALF = 0.25

# Frame geometry: 0.80 m long x 0.80 m inner width x 0.22 m inner height
FRAME_X_START = 1.00
FRAME_X_END = 1.80
FRAME_HEIGHT = 0.220
FRAME_INNER_HALF_Y = 0.400
FRAME_WALL_THICK = 0.040

# Phase schedule (seconds, total 12.2 s at 50 Hz)
T_STAND_INIT = 0.50
T_CROUCH_END = 2.10
T_SETTLE_LOW_END = 2.50
T_DRIVE_END = 7.90
T_BRAKE_END = 8.30
T_STAND_UP_END = 10.50
T_TOTAL = 12.20

DRIVE_SPEED_MPS = 0.70
TARGET_MARGIN_RAD = 0.05

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
STAND_ASSET_DIR = REPO_ROOT / "站立行走转弯" / "老狗后曲0°／+40°／−62°"
DEFAULT_STAND_XML = STAND_ASSET_DIR / "16DOG-URDF-2_stand_40_62.xml"


def find_meshes_dir() -> Path:
    """Locate STL meshes locally or in the shared stand-pose directory."""
    candidates = (
        EXP_DIR / "meshes",
        STAND_ASSET_DIR / "meshes",
        EXP_DIR.parents[1] / "MuJoCo_Ready" / "meshes",
    )
    for path in candidates:
        if path.is_dir() and any(path.glob("*.STL")):
            return path
    raise FileNotFoundError(
        "Could not locate STL meshes in ./meshes or ../../站立行走转弯/老狗后曲0°／+40°／−62°/meshes"
    )


def load_frame_model(xml_path: Path) -> mj.MjModel:
    """Compile scene XML via MjSpec virtual assets so Windows Chinese paths work reliably."""
    meshes_dir = find_meshes_dir()
    assets = {f"meshes/{p.name}": p.read_bytes() for p in meshes_dir.glob("*.STL")}
    spec = mj.MjSpec.from_string(Path(xml_path).read_text(encoding="utf-8"), assets=assets)
    return spec.compile()


def smoothstep(s: float) -> float:
    s = max(0.0, min(1.0, s))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def leg_wheel_dx(thigh: float, calf: float) -> float:
    """Horizontal offset of wheel center relative to thigh pivot along +X."""
    return -L1_THIGH * math.sin(thigh) - L2_CALF * math.sin(thigh + calf)


def quat_yaw(q: np.ndarray) -> float:
    w, qx, qy, qz = [float(v) for v in q]
    return math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def build_frame_scene_xml(source_xml: Path, out_xml: Path) -> Path:
    """Create a portable MuJoCo scene XML with a collidable 80x80x22 cm frame."""
    tree = ET.parse(source_xml)
    root = tree.getroot()
    root.set("model", "16DOG-URDF-2-frame-80x80x22")

    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", "meshes")

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", "1280")
    glob.set("offheight", "720")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    floor = worldbody.find("geom[@name='floor']")
    assert floor is not None
    floor.set("pos", "2.0 0 0")
    floor.set("size", "10 10 0.1")

    for g in list(worldbody.findall("geom")):
        if g.get("name", "").startswith("frame_"):
            worldbody.remove(g)

    cx = 0.5 * (FRAME_X_START + FRAME_X_END)
    hx = 0.5 * (FRAME_X_END - FRAME_X_START)
    hz_top = 0.5 * FRAME_WALL_THICK
    hy_wall = 0.5 * FRAME_WALL_THICK
    hz_side = 0.5 * FRAME_HEIGHT

    # Top plate: bottom face strictly at z = 0.220 m
    ET.SubElement(
        worldbody,
        "geom",
        name="frame_top",
        type="box",
        pos=f"{cx:.4f} 0 {FRAME_HEIGHT + hz_top:.4f}",
        size=f"{hx:.4f} {FRAME_INNER_HALF_Y + FRAME_WALL_THICK:.4f} {hz_top:.4f}",
        contype="2",
        conaffinity="1",
        rgba="0.90 0.22 0.15 0.55",
    )
    # Left & right side walls: inner faces strictly at y = +-0.400 m
    for name, sign in (("frame_left", 1.0), ("frame_right", -1.0)):
        ET.SubElement(
            worldbody,
            "geom",
            name=name,
            type="box",
            pos=f"{cx:.4f} {sign * (FRAME_INNER_HALF_Y + hy_wall):.4f} {hz_side:.4f}",
            size=f"{hx:.4f} {hy_wall:.4f} {hz_side:.4f}",
            contype="2",
            conaffinity="1",
            rgba="0.22 0.30 0.40 0.40",
        )

    # Visual-only opaque corner posts for clear visual framing
    for idx, (px, py) in enumerate(
        [
            (FRAME_X_START, FRAME_INNER_HALF_Y + hy_wall),
            (FRAME_X_START, -(FRAME_INNER_HALF_Y + hy_wall)),
            (FRAME_X_END, FRAME_INNER_HALF_Y + hy_wall),
            (FRAME_X_END, -(FRAME_INNER_HALF_Y + hy_wall)),
        ],
        start=1,
    ):
        ET.SubElement(
            worldbody,
            "geom",
            name=f"frame_post_{idx}",
            type="box",
            pos=f"{px:.4f} {py:.4f} {hz_side:.4f}",
            size=f"0.02 0.02 {hz_side:.4f}",
            contype="0",
            conaffinity="0",
            rgba="0.22 0.24 0.28 1.0",
        )

    ET.indent(tree)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
    return out_xml


class Frame22cmController:
    """50 Hz closed-loop motion controller for passing through an 80x80x22 cm frame."""

    def __init__(self, dt_ctrl: float = 0.02) -> None:
        self.dt_ctrl = dt_ctrl
        self.hip_int = np.zeros(4, dtype=np.float64)
        self.y_int = 0.0
        self.prev_f_dx = leg_wheel_dx(STAND_LEGS[1], STAND_LEGS[2])
        self.prev_r_dx = leg_wheel_dx(STAND_LEGS[7], STAND_LEGS[8])

    def reset(self) -> None:
        self.hip_int[:] = 0.0
        self.y_int = 0.0
        self.prev_f_dx = leg_wheel_dx(STAND_LEGS[1], STAND_LEGS[2])
        self.prev_r_dx = leg_wheel_dx(STAND_LEGS[7], STAND_LEGS[8])

    def step(
        self,
        t: float,
        qpos: np.ndarray,
        leg_qadr: np.ndarray,
        leg_bounds: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        if t < T_STAND_INIT:
            lt = STAND_LEGS.copy()
            v_base = 0.0
            phase = "STAND_INIT"
        elif t < T_CROUCH_END:
            s = smoothstep((t - T_STAND_INIT) / (T_CROUCH_END - T_STAND_INIT))
            lt = (1.0 - s) * STAND_LEGS + s * LOW22_LEGS
            v_base = 0.0
            phase = "CROUCH"
        elif t < T_SETTLE_LOW_END:
            lt = LOW22_LEGS.copy()
            v_base = 0.0
            phase = "SETTLE_LOW"
        elif t < T_DRIVE_END:
            lt = LOW22_LEGS.copy()
            if t < T_SETTLE_LOW_END + 0.60:
                v_base = DRIVE_SPEED_MPS * smoothstep((t - T_SETTLE_LOW_END) / 0.60)
            elif t > T_DRIVE_END - 0.60:
                v_base = DRIVE_SPEED_MPS * (1.0 - smoothstep((t - (T_DRIVE_END - 0.60)) / 0.60))
            else:
                v_base = DRIVE_SPEED_MPS
            phase = "DRIVE_THROUGH"
        elif t < T_BRAKE_END:
            lt = LOW22_LEGS.copy()
            v_base = 0.0
            phase = "BRAKE_LOW"
        elif t < T_STAND_UP_END:
            s = smoothstep((t - T_BRAKE_END) / (T_STAND_UP_END - T_BRAKE_END))
            lt = (1.0 - s) * LOW22_LEGS + s * STAND_LEGS
            v_base = 0.45 * math.sin(math.pi * s)
            phase = "STAND_UP"
        else:
            lt = STAND_LEGS.copy()
            v_base = 0.0
            phase = "STAND_HOLD"

        hip_idx = [0, 3, 6, 9]
        if phase in ("STAND_UP", "STAND_HOLD"):
            q_hip = qpos[leg_qadr[hip_idx]]
            err_hip = lt[hip_idx] - q_hip
            self.hip_int = np.where(err_hip * self.hip_int < 0.0, self.hip_int * 0.5, self.hip_int)
            self.hip_int = np.clip(self.hip_int + err_hip * self.dt_ctrl, -0.28, 0.28)
            lt[hip_idx] += 1.2 * self.hip_int

        cur_f_dx = leg_wheel_dx(float(lt[1]), float(lt[2]))
        cur_r_dx = leg_wheel_dx(float(lt[7]), float(lt[8]))
        v_f_leg = (cur_f_dx - self.prev_f_dx) / self.dt_ctrl
        v_r_leg = (cur_r_dx - self.prev_r_dx) / self.dt_ctrl
        self.prev_f_dx, self.prev_r_dx = cur_f_dx, cur_r_dx

        # Centerline tracking (y + yaw PI heading) while rolling
        if v_base > 0.05:
            y = float(qpos[1])
            yaw = quat_yaw(qpos[3:7])
            self.y_int = float(np.clip(self.y_int + y * self.dt_ctrl, -0.15, 0.15))
            yaw_des = float(np.clip(-1.2 * y - 0.3 * self.y_int, -0.35, 0.35))
            vy_corr = float(np.clip(1.5 * (yaw_des - yaw), -0.40, 0.40))
        else:
            vy_corr = 0.0

        lt = np.clip(lt, leg_bounds[:, 0] + TARGET_MARGIN_RAD, leg_bounds[:, 1] - TARGET_MARGIN_RAD)
        wheel_vel = np.array(
            [
                np.clip((v_base + v_f_leg + vy_corr) / WHEEL_RADIUS, -30.0, 30.0),
                np.clip((v_base + v_f_leg - vy_corr) / WHEEL_RADIUS, -30.0, 30.0),
                np.clip((v_base + v_r_leg + vy_corr) / WHEEL_RADIUS, -30.0, 30.0),
                np.clip((v_base + v_r_leg - vy_corr) / WHEEL_RADIUS, -30.0, 30.0),
            ],
            dtype=np.float64,
        )
        return lt, wheel_vel, phase
