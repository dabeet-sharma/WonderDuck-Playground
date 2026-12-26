"""Film one simulated attempt with the robot's detailed appearance.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.soccer.video goal.mp4 --seed 0

Needs ffmpeg and about 5 GB of memory, because the display meshes are detailed.
Use MUJOCO_GL=osmesa on a machine without a GPU.
"""

import argparse
from pathlib import Path
import subprocess

import mujoco
import numpy as np

from ..robot.resources import ROBOT_DIRECTORY
from .arena import ArenaCfg, SoccerSimulation, WALKING_POLICY, add_pitch, play

FPS = 25  # Every second control step.


def visual_model(width, height):
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIRECTORY / "mujoco/scene_visual.xml"))
    add_pitch(spec)
    spec.light("fill_light").castshadow = False  # One set of shadows is enough, and faster.
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--soccer", type=Path, help="Learned soccer policy, exported to ONNX")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    args = parser.parse_args()
    width, height = args.size

    simulation, poses = SoccerSimulation(WALKING_POLICY, soccer=args.soccer), []

    def record(sim, planner, time):
        if round(time * 50) % 2 == 0:
            poses.append(sim.data.qpos.copy())

    result = play(simulation, args.seed, ArenaCfg(find_goal=True), on_step=record)
    print(result)
    # Let the ball reach the net before the clip ends.
    for tick in range(75):
        simulation.set_velocity((0., 0., 0.))
        simulation.step()
        if tick % 2 == 0:
            poses.append(simulation.data.qpos.copy())

    model = visual_model(width, height)
    if model.nq != simulation.model.nq:
        raise ValueError("The visual and physics models have different joints")
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 1.9, -28., 60.
    focus = None
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
    ball = slice(simulation.ball_q, simulation.ball_q + 2)
    with mujoco.Renderer(model, height, width) as renderer:
        for pose in poses:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            target = np.array([*(pose[:2] + pose[ball]) / 2, .1])
            focus = target if focus is None else focus + .06 * (target - focus)
            camera.lookat[:] = focus + (.25, 0., 0.)
            renderer.update_scene(data, camera)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
