"""Film one simulated ride with the robot's detailed appearance.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.skateboard.video ride.mp4
    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.skateboard.video push.mp4 \
      --policy policies/skateboard/policy.onnx --seed 620002

Needs ffmpeg and about 5 GB of memory, because the display meshes are detailed.
Use MUJOCO_GL=osmesa on a machine without a GPU, where it takes a few minutes.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..robot.resources import ROBOT_DIRECTORY
from . import sessions
from .board import add_skateboard
from .evaluate import CARVE, ride
from .simulate import CONTROL_DT, SkateSimulation

FPS = 25  # Every second control step.


def visual_model(width, height):
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIRECTORY / "mujoco/scene_visual.xml"))
    add_skateboard(spec)
    for light in list(spec.lights)[1:]:
        light.castshadow = False  # One set of shadows is enough, and faster.
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=500000)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--speed", type=float, default=.6)
    parser.add_argument("--slope", type=float, default=1., help="degrees")
    parser.add_argument("--policy", type=Path, help="film an ordinary test ride of this trained policy instead")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size

    simulation, poses = sessions.simulation() if args.policy else SkateSimulation(), []

    def record(sim, step):
        if step % 2 == 0:
            poses.append(sim.data.qpos.copy())

    if args.policy:
        result = sessions.run((args.policy, "ordinary", args.seed),
                              lambda sim, clock, now: record(sim, round(clock / CONTROL_DT)))
        print(f"seed {args.seed}: asked for {result['asked']:.2f} m/s, rode at {result['speed']:.2f} m/s, "
              f"fell during: {result['fell_during'] or 'nothing'}")
    else:
        held, distance, _ = ride(simulation, args.seed, args.speed, args.slope, CARVE,
                                 seconds=args.seconds, on_step=record)
        print(f"seed {args.seed}: up for {held:.1f} s, rode {distance:.1f} m")

    model = visual_model(width, height)
    if model.nq != simulation.model.nq:
        raise ValueError("The visual and physics models have different joints")
    data, camera = mujoco.MjData(model), mujoco.MjvCamera()
    # The view hangs from the board: ahead of it and to the side the duck faces.
    camera.distance, camera.elevation, camera.azimuth = .75, -14., 125.
    focus = None
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    start = simulation.board_q
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        for pose in poses:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            target = np.array([*pose[start:start + 2], .13])
            focus = target if focus is None else focus + .25 * (target - focus)
            camera.lookat[:] = focus
            renderer.update_scene(data, camera)
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
