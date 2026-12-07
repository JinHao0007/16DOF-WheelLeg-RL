"""Portable physics verification, video rendering, and snapshot export for 16DOG-URDF-2 through 80x80x22 cm frame."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "glfw")

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from controller_22cm import (
    CONTROL_JOINTS,
    DEFAULT_STAND_XML,
    DRIVE_SPEED_MPS,
    FRAME_HEIGHT,
    FRAME_INNER_HALF_Y,
    FRAME_X_END,
    FRAME_X_START,
    LOW22_LEGS,
    LOW22_POSE_DEG,
    REPO_ROOT,
    STAND_KEY,
    STAND_LEGS,
    T_TOTAL,
    Frame22cmController,
    build_frame_scene_xml,
    load_frame_model,
)

EXP_DIR = Path(__file__).resolve().parent
SCENE_XML = EXP_DIR / "scene_80x80x22.xml"


def _quat_roll_pitch_deg(q: np.ndarray) -> tuple[float, float]:
    w, qx, qy, qz = [float(v) for v in q]
    roll = math.atan2(2.0 * (w * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * qy - qz * qx))))
    return math.degrees(roll), math.degrees(pitch)


def _capture_view(
    model: mj.MjModel,
    data: mj.MjData,
    lookat: np.ndarray,
    azimuth: float,
    elevation: float,
    distance: float,
) -> Image.Image:
    renderer = mj.Renderer(model, height=480, width=640)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.azimuth = azimuth
    cam.elevation = elevation
    cam.distance = distance
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    renderer.close()
    return Image.fromarray(img)


def main() -> None:
    t0 = time.perf_counter()
    if DEFAULT_STAND_XML.exists():
        build_frame_scene_xml(DEFAULT_STAND_XML, SCENE_XML)
    model = load_frame_model(SCENE_XML)
    data = mj.MjData(model)

    act_ids = np.array([model.actuator(f"{n}_ctrl").id for n in CONTROL_JOINTS], dtype=np.int32)
    leg_jids = [model.joint(n).id for n in CONTROL_JOINTS[:12]]
    leg_qadr = np.array([int(model.jnt_qposadr[j]) for j in leg_jids], dtype=np.int32)
    leg_bounds = np.array([model.jnt_range[j] for j in leg_jids], dtype=np.float64)

    floor_id = model.geom("floor").id
    frame_gids = {model.geom(n).id for n in ("frame_top", "frame_left", "frame_right")}

    col_verts: dict[int, np.ndarray] = {}
    wheel_gids: set[int] = set()
    for gid in range(model.ngeom):
        name = model.geom(gid).name
        if name == "floor" or name.startswith("frame_") or name.endswith("_visual"):
            continue
        mid = int(model.geom_dataid[gid])
        if mid < 0:
            continue
        start = int(model.mesh_vertadr[mid])
        count = int(model.mesh_vertnum[mid])
        col_verts[gid] = model.mesh_vert[start : start + count].copy()
        if "_wheel_" in name:
            wheel_gids.add(gid)

    mj.mj_resetDataKeyframe(model, data, model.key(STAND_KEY).id)
    mj.mj_forward(model, data)

    dt_phys = float(model.opt.timestep)
    substeps = 10
    dt_ctrl = dt_phys * substeps
    n_ctrl = int(round(T_TOTAL / dt_ctrl))

    ctrl = Frame22cmController(dt_ctrl=dt_ctrl)

    max_penetration_rad = 0.0
    peak_leg_torque = 0.0
    peak_wheel_torque = 0.0
    non_wheel_floor_contacts: set[str] = set()
    frame_contacts: set[tuple[str, str]] = set()
    self_collisions: set[tuple[str, str]] = set()

    frame_entered = False
    frame_exited = False
    frame_max_z = 0.0
    frame_max_z_geom = ""
    frame_max_abs_y = 0.0
    frame_max_abs_y_geom = ""
    frame_min_nw_z = 1e9
    frame_min_nw_geom = ""
    frame_max_width = 0.0
    max_base_abs_y_in_frame = 0.0
    max_x_reached = 0.0
    max_abs_y = 0.0
    max_roll_deg = 0.0
    max_pitch_deg = 0.0

    vid_renderer = mj.Renderer(model, height=480, width=864)
    vid_cam = mj.MjvCamera()
    mj.mjv_defaultCamera(vid_cam)
    vid_cam.type = mj.mjtCamera.mjCAMERA_TRACKING
    vid_cam.trackbodyid = model.body("base").id
    vid_cam.distance = 2.05
    vid_cam.azimuth = -112.0
    vid_cam.elevation = -14.0
    vid_cam.lookat[:] = [0.0, 0.0, 0.15]

    frames = []
    replay_qpos = []
    midframe_captured = False
    mid_panels: dict[str, Image.Image] = {}

    for k in range(n_ctrl):
        t = k * dt_ctrl
        leg_target, wheel_vel, _ = ctrl.step(t, data.qpos, leg_qadr, leg_bounds)
        data.ctrl[act_ids[:12]] = leg_target
        data.ctrl[act_ids[12:]] = wheel_vel

        for _ in range(substeps):
            mj.mj_step(model, data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            q_leg = data.qpos[leg_qadr]
            over = max(0.0, float(np.maximum(leg_bounds[:, 0] - q_leg, q_leg - leg_bounds[:, 1]).max()))
            if over > max_penetration_rad:
                max_penetration_rad = over
            peak_leg_torque = max(peak_leg_torque, float(np.abs(data.actuator_force[act_ids[:12]]).max()))
            peak_wheel_torque = max(peak_wheel_torque, float(np.abs(data.actuator_force[act_ids[12:]]).max()))

            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in frame_gids or g2 in frame_gids:
                    frame_contacts.add((model.geom(g1).name, model.geom(g2).name))
                elif floor_id in (g1, g2):
                    other = g2 if g1 == floor_id else g1
                    if other not in wheel_gids:
                        non_wheel_floor_contacts.add(model.geom(other).name)
                else:
                    self_collisions.add(tuple(sorted((model.geom(g1).name, model.geom(g2).name))))

        robot_x_min, robot_x_max = 1e9, -1e9
        cur_max_z, cur_max_z_g = -1e9, ""
        cur_max_y_abs, cur_max_y_g = 0.0, ""
        cur_min_nw_z, cur_min_nw_g = 1e9, ""
        cur_min_y, cur_max_y = 1e9, -1e9
        in_frame = False
        for gid, verts in col_verts.items():
            rot = data.geom_xmat[gid].reshape(3, 3)
            pos = data.geom_xpos[gid]
            wx = verts @ rot[0] + pos[0]
            wy = verts @ rot[1] + pos[1]
            wz = verts @ rot[2] + pos[2]
            xlo, xhi = float(wx.min()), float(wx.max())
            ylo, yhi = float(wy.min()), float(wy.max())
            zlo, zhi = float(wz.min()), float(wz.max())
            yabs = max(abs(ylo), abs(yhi))
            robot_x_min = min(robot_x_min, xlo)
            robot_x_max = max(robot_x_max, xhi)
            cur_min_y = min(cur_min_y, ylo)
            cur_max_y = max(cur_max_y, yhi)
            if xhi >= FRAME_X_START and xlo <= FRAME_X_END:
                in_frame = True
            if zhi > cur_max_z:
                cur_max_z, cur_max_z_g = zhi, model.geom(gid).name
            if yabs > cur_max_y_abs:
                cur_max_y_abs, cur_max_y_g = yabs, model.geom(gid).name
            if gid not in wheel_gids and zlo < cur_min_nw_z:
                cur_min_nw_z, cur_min_nw_g = zlo, model.geom(gid).name

        if in_frame:
            frame_entered = True
            if cur_max_z > frame_max_z:
                frame_max_z, frame_max_z_geom = cur_max_z, cur_max_z_g
            if cur_max_y_abs > frame_max_abs_y:
                frame_max_abs_y, frame_max_abs_y_geom = cur_max_y_abs, cur_max_y_g
            if cur_min_nw_z < frame_min_nw_z:
                frame_min_nw_z, frame_min_nw_geom = cur_min_nw_z, cur_min_nw_g
            frame_max_width = max(frame_max_width, cur_max_y - cur_min_y)
            max_base_abs_y_in_frame = max(max_base_abs_y_in_frame, abs(float(data.qpos[1])))
        if frame_entered and robot_x_min > FRAME_X_END:
            frame_exited = True

        max_x_reached = max(max_x_reached, float(data.qpos[0]))
        max_abs_y = max(max_abs_y, abs(float(data.qpos[1])))
        roll_d, pitch_d = _quat_roll_pitch_deg(data.qpos[3:7])
        max_roll_deg = max(max_roll_deg, abs(roll_d))
        max_pitch_deg = max(max_pitch_deg, abs(pitch_d))

        replay_qpos.append(data.qpos.copy())

        if not midframe_captured and float(data.qpos[0]) >= 0.5 * (FRAME_X_START + FRAME_X_END):
            look_mid = np.array([float(data.subtree_com[model.body("base").id, 0]), 0.0, 0.13])
            mid_panels["side"] = _capture_view(model, data, look_mid, azimuth=-90.0, elevation=-6.0, distance=1.40)
            mid_panels["front"] = _capture_view(model, data, look_mid, azimuth=0.0, elevation=-6.0, distance=1.35)
            mid_panels["iso"] = _capture_view(model, data, look_mid, azimuth=-45.0, elevation=-16.0, distance=1.55)
            midframe_captured = True

        if k % 2 == 0:
            vid_renderer.update_scene(data, camera=vid_cam)
            frames.append(vid_renderer.render().copy())

    vid_renderer.close()

    look_end = np.array([float(data.subtree_com[model.body("base").id, 0]), 0.0, 0.24])
    end_panel = _capture_view(model, data, look_end, azimuth=-45.0, elevation=-16.0, distance=1.45)

    final_base_z = float(data.qpos[2])
    final_leg_err_deg = float(np.degrees(np.abs(data.qpos[leg_qadr] - STAND_LEGS).max()))

    top_clr_cm = (FRAME_HEIGHT - frame_max_z) * 100.0
    side_clr_cm = (FRAME_INNER_HALF_Y - frame_max_abs_y) * 100.0

    canvas = Image.new("RGB", (1280, 960), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    items = [
        (mid_panels["side"], (0, 0), f"Inside 80x80x22cm | Side (max_z={frame_max_z*100:.2f}cm, top_clr={top_clr_cm:+.2f}cm)"),
        (mid_panels["front"], (640, 0), f"Inside 80x80x22cm | Front (max|y|={frame_max_abs_y*100:.2f}cm, side_clr={side_clr_cm:+.2f}cm)"),
        (mid_panels["iso"], (0, 480), "Inside 80x80x22cm | 3/4 View (all 4 knees backward)"),
        (end_panel, (640, 480), f"Final Recovery | stand_40_62 (z={final_base_z:.3f}m, err={final_leg_err_deg:.2f} deg)"),
    ]
    for img_p, xy, label in items:
        canvas.paste(img_p, xy)
        draw.rectangle([xy[0] + 8, xy[1] + 8, xy[0] + 620, xy[1] + 32], fill=(15, 18, 22))
        draw.text((xy[0] + 14, xy[1] + 13), label, fill=(240, 244, 248))
    canvas.save(EXP_DIR / "under_80x80x22_views.png")

    imageio.mimsave(str(EXP_DIR / "pass_80x80x22.mp4"), frames, fps=25)
    np.savez_compressed(EXP_DIR / "pass_80x80x22_replay.npz", qpos=np.stack(replay_qpos), dt=dt_ctrl)

    passed = (
        frame_entered
        and frame_exited
        and len(frame_contacts) == 0
        and frame_max_z < FRAME_HEIGHT
        and frame_max_abs_y < FRAME_INNER_HALF_Y
        and max_penetration_rad == 0.0
        and len(non_wheel_floor_contacts) == 0
        and len(self_collisions) == 0
        and final_base_z > 0.375
        and final_leg_err_deg < 3.5
    )

    metrics = {
        "passed": passed,
        "frame_x_range_m": [FRAME_X_START, FRAME_X_END],
        "frame_inner_width_m": 2.0 * FRAME_INNER_HALF_Y,
        "frame_inner_height_m": FRAME_HEIGHT,
        "frame_entered": frame_entered,
        "frame_exited": frame_exited,
        "frame_contacts": sorted([list(p) for p in frame_contacts]),
        "frame_max_robot_z_m": frame_max_z,
        "frame_max_robot_z_geom": frame_max_z_geom,
        "frame_top_clearance_cm": top_clr_cm,
        "frame_max_abs_y_m": frame_max_abs_y,
        "frame_max_abs_y_geom": frame_max_abs_y_geom,
        "frame_side_clearance_cm": side_clr_cm,
        "frame_min_non_wheel_z_m": frame_min_nw_z,
        "frame_min_non_wheel_geom": frame_min_nw_geom,
        "frame_max_width_m": frame_max_width,
        "max_base_abs_y_in_frame_m": max_base_abs_y_in_frame,
        "max_penetration_rad": max_penetration_rad,
        "non_wheel_floor_contacts": sorted(non_wheel_floor_contacts),
        "self_collisions": sorted([list(p) for p in self_collisions]),
        "peak_leg_torque_nm": peak_leg_torque,
        "peak_wheel_torque_nm": peak_wheel_torque,
        "max_x_reached_m": max_x_reached,
        "max_abs_y_m": max_abs_y,
        "max_roll_deg": max_roll_deg,
        "max_pitch_deg": max_pitch_deg,
        "final_base_z_m": final_base_z,
        "final_stand_leg_err_deg": final_leg_err_deg,
        "drive_speed_mps": DRIVE_SPEED_MPS,
        "low_pose_deg": LOW22_POSE_DEG,
        "low_pose_rad": LOW22_LEGS.tolist(),
        "stand_pose_deg": [0.0, 40.0, -62.0],
        "elapsed_s": time.perf_counter() - t0,
    }
    contract = {
        "source_model": DEFAULT_STAND_XML.relative_to(REPO_ROOT).as_posix(),
        "scene_xml": SCENE_XML.relative_to(REPO_ROOT).as_posix(),
        "stand_key": STAND_KEY,
        "control_hz": 50,
        "physics_dt": dt_phys,
        "total_time_s": T_TOTAL,
        "stand_legs_rad": STAND_LEGS.tolist(),
        "low22_legs_rad": LOW22_LEGS.tolist(),
        "low22_pose_deg": LOW22_POSE_DEG,
    }
    (EXP_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (EXP_DIR / "contract.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    assert passed, "80x80x22 cm frame acceptance failed!"


if __name__ == "__main__":
    main()
