"""Film the pogo stick at real speed.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.pogo.video pogo.mp4 --ride

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..robot.resources import VISUAL_SCENE_XML
from ..running.video import coarsen
from .evaluate import HOLD, FIRST_SEED, POLICY, STILL, TESTS, run
from .stick import add_pogo_stick

FPS = 50  # One frame per control step.


def visual_model(width, height):
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    add_pogo_stick(spec)
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--test", choices=TESTS, default="bounce")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--seconds", type=float, default=10., help="how long to bounce")
    parser.add_argument("--ride", action="store_true", help="stand, bounce, stop and stand again")
    parser.add_argument("--hold", type=float, default=3., help="seconds of standing to show at the end of a ride")
    parser.add_argument("--azimuth", type=float, default=140)
    parser.add_argument("--stills", action="store_true", help="save six frames side by side instead of a video")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 640), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size
    motion = []
    result = run(args.policy, args.test, args.seed, seconds=args.seconds, record=motion,
                 still=STILL if args.ride else None)
    print(result)
    if args.ride and result["bounced"]:  # The test holds still for longer than anyone wants to watch.
        del motion[len(motion) - round((HOLD - args.hold) * FPS):]
    model = visual_model(width, height)
    data, option, camera = mujoco.MjData(model), mujoco.MjvOption(), mujoco.MjvCamera()
    option.sitegroup[:] = 0
    # The camera stands still, so that hops and drift can be judged.
    places = np.array(motion)[:, :2]
    camera.lookat[:] = [*(places.min(0) + places.max(0)) / 2, .19]
    camera.distance, camera.elevation, camera.azimuth = .7 + .8 * np.ptp(places, axis=0).max(), -8, args.azimuth
    with mujoco.Renderer(model, height, width) as renderer:
        def frame(pose):
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera, option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            return renderer.render()

        if args.stills:
            from PIL import Image
            chosen = [motion[i] for i in np.linspace(len(motion) // 3, len(motion) // 3 + 30, 6).astype(int)]
            Image.fromarray(np.hstack([frame(pose).copy() for pose in chosen])).save(args.output)
            return
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
        for pose in motion:
            ffmpeg.stdin.write(frame(pose).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
