"""Film the front flip, at real speed and then slowed down.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.flip.video flip.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import FIRST_SEED, POLICY, run

FPS = 50  # One frame per control step.


def between(motion, at):
    """The pose at step ``at``, which may lie between two steps."""
    low = min(int(at), len(motion) - 2)
    part, a, b = at - low, motion[low], motion[low + 1]
    if a[3:7] @ b[3:7] < 0:
        b = np.r_[b[:3], -b[3:7], b[7:]]
    value = (1 - part) * a + part * b
    value[3:7] /= np.linalg.norm(value[3:7])
    return value


def main(description=__doc__, policy=POLICY, attempt=run, azimuth=100, end=2.3, seconds=3.5,
         elevation=-9, distance=.95):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=policy)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=seconds)
    parser.add_argument("--slow", type=float, default=5., help="how many times slower to show it again; 0 for not")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 640), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    motion = []
    print(attempt(args.policy, "flip", args.seed, seconds=args.seconds, start=.7, record=motion))
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    option = mujoco.MjvOption()
    option.sitegroup[:] = 0
    order = list(np.arange(len(motion), dtype=float))
    if args.slow:
        order += list(np.arange(.5 * FPS, end * FPS, 1 / args.slow))
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    # The camera stands still beside the duck, so that the jump can be judged.
    places = np.array(motion)[:, :2]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*(places.min(0) + places.max(0)) / 2, .13]
    camera.distance, camera.elevation, camera.azimuth = distance, elevation, azimuth
    with mujoco.Renderer(model, height, width) as renderer:
        for at in order:
            data.qpos[:] = between(motion, at)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
