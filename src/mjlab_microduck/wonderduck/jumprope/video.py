"""Film the jump rope, at real speed and then two skips slowed down.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.jumprope.video jump-rope.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..flip.video import FPS
from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import FIRST_SEED, POLICY, SKIPS, TESTS, run
from .rope import TAU, add_rope


def between(motion, at):
    """The pose at step ``at``, which may lie between two steps. The rope's angle, the last value, only grows."""
    low = min(int(at), len(motion) - 2)
    part, a, b = at - low, motion[low], motion[low + 1].copy()
    b[-1] += TAU * (b[-1] < a[-1] - .1)
    if a[3:7] @ b[3:7] < 0:
        b[3:7] *= -1
    value = (1 - part) * a + part * b
    value[3:7] /= np.linalg.norm(value[3:7])
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--test", choices=TESTS, default="skip")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--skips", type=int, default=SKIPS)
    parser.add_argument("--slow", type=float, default=6., help="how many times slower to show two skips again; 0 for not")
    parser.add_argument("--azimuth", type=float, default=150)
    parser.add_argument("--distance", type=float, default=1.05)
    parser.add_argument("--stills", action="store_true", help="save six frames side by side instead of a video")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 640), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    motion = []
    print(run(args.policy, args.test, args.seed, skips=args.skips, record=motion, go_on=True))
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    add_rope(spec)
    model = spec.compile()
    data, option, camera = mujoco.MjData(model), mujoco.MjvOption(), mujoco.MjvCamera()
    option.sitegroup[:] = 0
    camera.lookat[:] = [0., 0., .19]
    camera.distance, camera.elevation, camera.azimuth = args.distance, -10, args.azimuth
    order = [(at, False) for at in np.arange(len(motion), dtype=float)]
    middle = len(motion) // 2
    if args.slow:
        order += [(at, True) for at in np.arange(middle, middle + 1.4 * FPS, 1 / args.slow)]
    if args.stills:
        order = [(middle + 6 * i, False) for i in range(6)]
    frames = []
    ffmpeg = None if args.stills else subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    with mujoco.Renderer(model, height, width) as renderer:
        for at, slow in order:
            data.qpos[:] = between(motion, at)
            mujoco.mj_forward(model, data)
            if slow:  # Low and from the side, to see the rope pass under the feet.
                camera.lookat[:] = [0., 0., .10]
                camera.distance, camera.elevation, camera.azimuth = .75, -4, 115
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            if args.stills:
                frames.append(renderer.render().copy())
            else:
                ffmpeg.stdin.write(renderer.render().tobytes())
    if args.stills:
        from PIL import Image
        Image.fromarray(np.concatenate(frames, 1)).save(args.output)
        return
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
