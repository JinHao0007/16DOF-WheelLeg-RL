"""Portable interactive MuJoCo viewer (replay or live closed-loop) for 16DOG-URDF-2 through 80x80x22 cm frame."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "glfw")

import mujoco as mj
import mujoco.viewer
import numpy as np

from controller_22cm import CONTROL_JOINTS, STAND_KEY, Frame22cmController, load_frame_model

EXP_DIR = Path(__file__).resolve().parent
SCENE_XML = EXP_DIR / "scene_80x80x22.xml"
REPLAY_NPZ = EXP_DIR / "pass_80x80x22_replay.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Play 16DOG-URDF-2 80x80x22 cm frame pass-through.")
    parser.add_argument("--check", action="store_true", help="Verify scene and replay load cleanly.")
    parser.add_argument("--live", action="store_true", help="Run real-time closed-loop simulation instead of replay.")
    args = parser.parse_args()

    model = load_frame_model(SCENE_XML)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key(STAND_KEY).id)
    mj.mj_forward(model, data)

    if args.check:
        rec = np.load(REPLAY_NPZ)
        print(
            f"frame_80x80x22 check OK: bodies={model.nbody} actuators={model.nu} "
            f"replay_frames={len(rec['qpos'])} dt={float(rec['dt']):.3f}s"
        )
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("base").id
        viewer.cam.distance = 2.05
        viewer.cam.azimuth = -112.0
        viewer.cam.elevation = -14.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.15]

        if args.live:
            act_ids = np.array([model.actuator(f"{n}_ctrl").id for n in CONTROL_JOINTS], dtype=np.int32)
            leg_jids = [model.joint(n).id for n in CONTROL_JOINTS[:12]]
            leg_qadr = np.array([int(model.jnt_qposadr[j]) for j in leg_jids], dtype=np.int32)
            leg_bounds = np.array([model.jnt_range[j] for j in leg_jids], dtype=np.float64)
            dt_phys = float(model.opt.timestep)
            substeps = 10
            dt_ctrl = dt_phys * substeps
            ctrl = Frame22cmController(dt_ctrl=dt_ctrl)
            k = 0
            while viewer.is_running():
                t0 = time.perf_counter()
                leg_target, wheel_vel, _ = ctrl.step(k * dt_ctrl, data.qpos, leg_qadr, leg_bounds)
                data.ctrl[act_ids[:12]] = leg_target
                data.ctrl[act_ids[12:]] = wheel_vel
                for _ in range(substeps):
                    mj.mj_step(model, data)
                viewer.sync()
                k += 1
                rem = dt_ctrl - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        else:
            rec = np.load(REPLAY_NPZ)
            qpos_seq = rec["qpos"]
            dt = float(rec["dt"])
            idx = 0
            while viewer.is_running():
                t0 = time.perf_counter()
                data.qpos[:] = qpos_seq[idx]
                mj.mj_forward(model, data)
                viewer.sync()
                idx = (idx + 1) % len(qpos_seq)
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)


if __name__ == "__main__":
    main()
