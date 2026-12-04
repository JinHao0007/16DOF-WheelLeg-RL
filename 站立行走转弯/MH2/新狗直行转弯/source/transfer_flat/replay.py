"""Play or export a saved rollout. The simulator never advances physics here."""
import argparse
from pathlib import Path
import time

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent


def main(root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--tag', default='best')
    parser.add_argument('--mode', default='left_backward')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    folder = (root / args.run).resolve()
    if not folder.is_relative_to(root) or Path(args.tag).name != args.tag:
        parser.error('Select a run and tag within the experiment')
    with np.load(folder / f'{args.tag}_replay.npz') as data:
        choices = data['modes'].tolist()
        if args.mode not in choices:
            parser.error(f'Choose a mode from {choices}')
        index = choices.index(args.mode)
        poses = data['qpos'][data['valid'][:, index], index]
        dt = float(data['dt'])
    if not len(poses):
        parser.error('No completed steps in this replay')
    name = 'model.mjb'
    if args.tag.startswith('old_'):
        name = 'old_model.mjb'
    elif args.tag.startswith('damped_'):
        name = 'damped_model.mjb'
    elif args.tag == 'reference':
        name = 'reference_model.mjb'
    model = mj.MjModel.from_binary_path(str(folder / name))
    if args.tag == 'reference':
        # The large tiled source terrain otherwise clips the robot at this close view.
        model.vis.map.znear = min(model.vis.map.znear, .035 / model.stat.extent)
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.75, 130, -24
    options = mj.MjvOption()
    options.geomgroup[1] = 0
    options.geomgroup[3] = 0

    def set_pose(pose, cam):
        data.qpos[:] = pose
        mj.mj_forward(model, data)
        cam.lookat[:] = pose[:3]

    if args.video:
        from imageio_ffmpeg import write_frames
        from PIL import Image, ImageDraw
        path = folder / f'{args.tag}_{args.mode}.mp4'
        width, height = 960, 540
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        with mj.Renderer(model, height=height, width=width) as renderer:
            writer = write_frames(str(path), (width, height), fps=1/(2*dt), quality=7, macro_block_size=2)
            writer.send(None)
            try:
                for frame in range(0, len(poses), 2):
                    set_pose(poses[frame], camera)
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    pic = Image.fromarray(renderer.render().copy())
                    draw = ImageDraw.Draw(pic)
                    draw.rectangle((0, 0, width, 34), fill=(20, 25, 33))
                    label = 'MXZ reference' if args.tag == 'reference' else f'16DOG / {args.tag}'
                    draw.text((12, 10), f'{label}  |  {args.mode}  |  {(frame+1)*dt:.2f} s', fill='white')
                    writer.send(np.asarray(pic).tobytes())
            finally:
                writer.close()
        print(path)
    else:
        from mujoco import viewer
        with viewer.launch_passive(model, data) as handle:
            with handle.lock():
                handle.cam.distance, handle.cam.azimuth, handle.cam.elevation = 1.75, 130, -24
                handle.opt.geomgroup[:] = options.geomgroup
            start = time.monotonic()
            while handle.is_running():
                frame = int((time.monotonic()-start)/dt) % len(poses)
                with handle.lock():
                    set_pose(poses[frame], handle.cam)
                handle.sync()
                time.sleep(.01)


if __name__ == '__main__':
    main()
