"""Film the moonwalk from the side, at real speed and then slowed down.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.moonwalk.video moonwalk.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..flip.video import between
from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import FIRST_SEED, POLICY, run

FPS = 50  # One frame per control step.


def stage(width, height, metres):
    """The detailed robot on a floor with a mark every 10 cm, to judge the gliding by."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    for index in range(-3, round(metres * 10) + 3):
        whole = index % 5 == 0
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-index / 10, 0, .0002], size=[.004 if whole else .0015, .13, .0002],
            contype=0, conaffinity=0, rgba=[1, .8, .1, 1] if whole else [.9, .9, .9, 1])
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=9.)
    parser.add_argument("--slow", type=float, default=1.5, help="seconds to repeat four times slower; 0 for none")
    parser.add_argument("--still", action="store_true", help="keep the camera in one place")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    motion = []
    # It stops for the last three seconds.
    print(run(args.policy, "stop", args.seed, seconds=args.seconds, record=motion))
    motion = motion[:-round(1.5 * FPS)]
    model = stage(width, height, -motion[-1][0])
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    order = [(at, False) for at in range(len(motion))]
    if args.slow:
        first = round(3 * FPS)
        order += [(index / 4, True) for index in range(4 * first, 4 * first + round(4 * args.slow * FPS))]
    middle = (motion[0][0] + motion[-1][0]) / 2
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height, width) as renderer:
        for at, slow in order:
            data.qpos[:] = between(motion, at)
            mujoco.mj_forward(model, data)
            if slow:
                camera.lookat[:] = [data.qpos[0], 0, .1]
                camera.distance, camera.elevation, camera.azimuth = .5, -8, 90
            else:
                camera.lookat[:] = [middle, 0, .12]
                camera.distance, camera.elevation, camera.azimuth = (.95 if args.still else .7), -9, 90
                if not args.still:
                    camera.lookat[0] = .3 * middle + .7 * data.qpos[0]
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
