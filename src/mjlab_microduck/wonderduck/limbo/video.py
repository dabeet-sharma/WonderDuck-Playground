"""Film the limbo: one duck, bar after bar, each lower than the last.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.limbo.video limbo.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco

from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import BAR_RADIUS, FIRST_SEED, POLICY, START, run

FPS = 50  # One frame per control step.
POST = .20  # Distance of the posts from the middle, metres.


def stage(width, height, bar):
    """The detailed robot, a bar on two posts, and a tick on them every centimetre."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    ghost = dict(contype=0, conaffinity=0)
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    for side in (-POST, POST):
        spec.worldbody.add_geom(type=cylinder, pos=[START, side, .16], size=[.005, .16, 0], rgba=[.95, .95, .95, 1], **ghost)
        spec.worldbody.add_geom(type=cylinder, pos=[START, side, .003], size=[.03, .003, 0], rgba=[.2, .2, .25, 1], **ghost)
        for tick in range(10, 31, 5):
            spec.worldbody.add_geom(type=cylinder, pos=[START, side, tick / 100], size=[.0056, .001, 0],
                                    rgba=[.1, .1, .15, 1], **ghost)
    for index in range(10):  # Striped, as at a party.
        middle = -POST * 1.08 + (index + .5) * POST * .216
        spec.worldbody.add_geom(type=box, pos=[START, middle, bar + BAR_RADIUS], size=[BAR_RADIUS, POST * .108, BAR_RADIUS],
                                rgba=[1, .25, .15, 1] if index % 2 else [1, .95, .9, 1], **ghost)
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--heights", type=float, nargs="+", default=(.22, .18, .16))
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    for bar in args.heights:
        motion = []
        print(f"{100 * bar:g} cm", run(args.policy, "normal", args.seed, bar, record=motion))
        model = stage(width, height, bar)
        data = mujoco.MjData(model)
        with mujoco.Renderer(model, height, width) as renderer:
            for pose in motion[round(.6 * FPS):-round(1.2 * FPS)]:
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [.35 * START + .65 * data.qpos[0], 0, .12]
                camera.distance, camera.elevation, camera.azimuth = .95, -9, 65
                renderer.update_scene(data, camera, option)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
                ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
