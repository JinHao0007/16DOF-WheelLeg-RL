"""Replay a saved 16DOG rollout in the native MuJoCo viewer."""

import argparse
from gzip import decompress
from pathlib import Path
import time

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent


def load_model():
    name = 'model.mjb'
    archive = ROOT / 'model' / f'{name}.gz'
    # Use the original evaluation model and pass its contents through MuJoCo's virtual filesystem.
    return mujoco.MjModel.from_binary_path(name, assets={name: decompress(archive.read_bytes())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', choices=('model_0200', 'adapted_0000'), default='model_0200')
    parser.add_argument('--mode', default='left08_start_stop')
    parser.add_argument('--list', action='store_true', help='list the recorded scenarios')
    args = parser.parse_args()

    with np.load(ROOT / 'replays' / f'{args.tag}_replay.npz') as replay:
        modes = replay['modes'].tolist()
        if args.list:
            print('\n'.join(modes))
            return
        if args.mode not in modes:
            parser.error(f'Choose a mode from {modes}')
        index = modes.index(args.mode)
        poses = replay['qpos'][replay['valid'][:, index], index]
        dt = float(replay['dt'])

    from mujoco import viewer

    model = load_model()
    data = mujoco.MjData(model)
    with viewer.launch_passive(model, data) as handle:
        with handle.lock():
            handle.cam.distance, handle.cam.azimuth, handle.cam.elevation = 1.75, 130, -24
            handle.opt.geomgroup[1] = 0
            handle.opt.geomgroup[3] = 0
        start = time.monotonic()
        while handle.is_running():
            frame = int((time.monotonic() - start) / dt) % len(poses)
            with handle.lock():
                data.qpos[:] = poses[frame]
                mujoco.mj_forward(model, data)
                handle.cam.lookat[:] = poses[frame, :3]
            handle.sync()
            time.sleep(0.01)


if __name__ == '__main__':
    main()
