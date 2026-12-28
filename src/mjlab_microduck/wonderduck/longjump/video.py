"""Film the long jump, at real speed and then slowed down.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.longjump.video jump.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..flip.video import FPS, between
from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import FIRST_SEED, POLICY, RUN_UP, dig, run


def stage(width, height, gap):
    """The detailed robot and the trench, with its edges marked."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    spec.stat.extent = 1.  # The camera's nearest distance follows from this, not from the wide floor.
    ground = spec.geom("ground")
    for platform in dig(spec, gap):
        platform.material = ground.material
        platform.size[1] = 40  # Up to the horizon.
    ground.material = ""
    ground.rgba = [.03, .03, .04, 1]
    for edge, side in ((RUN_UP, -1), (RUN_UP + gap, 1)):
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=[edge + side * .006, 0, .0003], size=[.006, 40, .0004],
            contype=0, conaffinity=0, rgba=[1, .8, .1, 1])
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--gap", type=float, default=.14, help="metres")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=4.2)
    parser.add_argument("--slow", type=float, default=5., help="how many times slower to show the jump again; 0 for not")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 640), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    motion = []
    print(run(args.policy, "normal", args.seed, args.gap, seconds=args.seconds, record=motion))
    model = stage(width, height, args.gap)
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    order = [(at, False) for at in np.arange(len(motion), dtype=float)]
    if args.slow:
        middle = next(i for i, pose in enumerate(motion) if pose[0] > RUN_UP + args.gap / 2)
        order += [(at, True) for at in np.arange(middle - .4 * FPS, middle + .5 * FPS, 1 / args.slow)]
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    camera = mujoco.MjvCamera()
    with mujoco.Renderer(model, height, width) as renderer:
        for at, slow in order:
            data.qpos[:] = between(motion, at)
            mujoco.mj_forward(model, data)
            if slow:  # Still, level with the trench.
                camera.lookat[:] = [RUN_UP + args.gap / 2, 0, .08]
                camera.distance, camera.elevation, camera.azimuth = .75, -10, 100
            else:
                camera.lookat[:] = [data.qpos[0], 0, .07]
                camera.distance, camera.elevation, camera.azimuth = .95, -16, 110
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
