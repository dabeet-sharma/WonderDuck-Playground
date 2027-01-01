"""Film the trained policy climbing stairs, at real speed.

    MUJOCO_GL=egl uv run python experiments/stairs/video.py stairs.mp4 --heights 30 40 50
    ... video.py updown.mp4 --policy policies/stairs/updown.onnx --heights 40 40 --directions up down --stand 2

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

import argparse
from pathlib import Path
import subprocess

from evaluate import LANDING, START_X, simulate
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mjlab_microduck.wonderduck.robot.resources import VISUAL_SCENE_XML
from mjlab_microduck.wonderduck.running.video import coarsen
from mjlab_microduck.wonderduck.tasks.stair_terrain import Staircase, add_columns

POLICY = Path(__file__).resolve().parents[2] / "policies/stairs/policy.onnx"
FPS = 50  # One frame per control step.
TRAINED_MM = 40  # The tallest step in training.
COLORS = ([.16, .40, .58, 1.], [.10, .27, .42, 1.])


def stage(width, height, stairs):
    """The detailed robot on the same stairs, drawn narrower than they are in the test."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    coarsen(spec)
    spec.stat.extent = 1.
    for geom in list(spec.worldbody.geoms):
        if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    for index, geom in enumerate(add_columns(spec.worldbody, stairs, START_X, stairs.top_x + LANDING, .3)):
        geom.rgba = COLORS[index % 2]
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--heights", type=float, nargs="+", default=[30, 40, 50], help="step heights in mm")
    parser.add_argument("--tread", type=float, default=120., help="tread depth in mm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 100, 101], help="one for each height")
    parser.add_argument("--directions", nargs="+", choices=("up", "down"), default=[],
                        help="one for each height; up when left out")
    parser.add_argument("--stand", type=float, default=0., help="seconds of standing still after each flight")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 640), metavar=("W", "H"))
    args = parser.parse_args()
    if len(args.seeds) < len(args.heights):
        parser.error("give one seed for each height")
    width, height = args.size
    font = ImageFont.load_default(size=height // 22)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    directions = args.directions + ["up"] * (len(args.heights) - len(args.directions))
    for step_mm, seed, direction in zip(args.heights, args.seeds, directions):
        stairs, motion = Staircase(step_mm / 1000., args.tread / 1000., 6), []
        result = simulate(args.policy, stairs, seed, down=direction == "down", stand=args.stand,
                          on_step=lambda sim, step: motion.append(
                              sim.data.qpos[sim.root_qpos:sim.root_qpos + 21].copy()))
        print(step_mm, "mm", direction, result, flush=True)
        text = (f"{direction} {step_mm:g} mm steps" if args.directions else f"{step_mm:g} mm steps") + (
            ", taller than in training" if step_mm > TRAINED_MM else "")
        model = stage(width, height, stairs)
        data, camera, option = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.MjvOption()
        option.sitegroup[:] = 0
        level = motion[0][2]
        with mujoco.Renderer(model, height, width) as renderer:
            for pose in motion:
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                level += .04 * (pose[2] - level)  # Rise smoothly instead of bobbing with every step.
                camera.lookat[:] = [pose[0] + .03, 0, level - .05]
                camera.distance, camera.elevation, camera.azimuth = .75, -14, 60
                renderer.update_scene(data, camera, option)
                for flag in (mujoco.mjtRndFlag.mjRND_REFLECTION, mujoco.mjtRndFlag.mjRND_SHADOW):
                    renderer.scene.flags[flag] = False
                picture = Image.fromarray(renderer.render())
                ImageDraw.Draw(picture).text((height // 40, height // 40), text, font=font, fill="white",
                                             stroke_width=2, stroke_fill="black")
                ffmpeg.stdin.write(np.asarray(picture).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
