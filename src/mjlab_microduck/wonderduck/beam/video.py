"""Film the duck on the balance beam, from the side and then from ahead.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.beam.video balance-beam.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco

from ..flip.video import between
from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import BEHIND, FIRST_SEED, LENGTH, POLICY, run
from .task import HEIGHT, add_beam

FPS = 50  # One frame per control step.
WOOD = [.80, .58, .34, 1]


def stage(width, height, beam_width):
    """The detailed robot on the beam, with a line where it should stop."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    add_beam(spec, width=beam_width, length=LENGTH, start=-BEHIND).rgba = WOOD
    for end in (-BEHIND, LENGTH - BEHIND):
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, pos=[end, 0, HEIGHT / 2], size=[.004, beam_width / 2 + .001, HEIGHT / 2 + .0005],
            contype=0, conaffinity=0, rgba=[.45, .28, .14, 1])
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--width", type=float, default=.05, help="width of the beam, metres")
    parser.add_argument("--side-only", action="store_true", help="leave out the second view")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    motion = []
    print(run(args.policy, "walk", args.width, args.seed, record=motion))
    model = stage(width, height, args.width)
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    camera = mujoco.MjvCamera()
    order = [(at, "side") for at in range(len(motion))]
    if not args.side_only:
        order += [(at, "ahead") for at in range(len(motion))]
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height, width) as renderer:
        for at, view in order:
            data.qpos[:] = between(motion, at)
            mujoco.mj_forward(model, data)
            camera.lookat[:] = [data.qpos[0], 0, HEIGHT + .08]
            if view == "side":
                camera.distance, camera.elevation, camera.azimuth = .75, -14, 125
            else:
                camera.distance, camera.elevation, camera.azimuth = .6, -12, 180
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
