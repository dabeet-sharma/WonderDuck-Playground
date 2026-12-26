"""Film one simulated docking with the robot's detailed appearance, at twice its real speed.

    MUJOCO_GL=egl uv run --with opencv-python-headless python hardware/wonderdock/routine/video.py sitstand.onnx dock.mp4

Needs ffmpeg and about 5 GB of memory. Use MUJOCO_GL=osmesa on a machine without a GPU.
"""

import argparse
import math
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np

from dock_physics import CAD_BACK, SEAT_Z, Duck
from evaluate import run
from localize import TAG_ID, TAG_POSITION, TAG_SIZE
from mjlab_microduck.wonderduck.robot.resources import ROBOT_DIRECTORY

PARTS = Path(__file__).resolve().parents[1] / "sim/parts"
COLOURS = dict(body=(.12, .3, .55, 1), lid=(.12, .3, .55, 1), sign=(.93, .92, .87, 1), mount=(.17, .18, .19, 1),
               tail=(.88, .48, .12, 1))
FPS, EVERY = 25, 4        # one picture for every fourth 20 ms step


def visual_model(width, height):
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIRECTORY / "mujoco/scene_visual.xml"))
    quarter = (math.sqrt(.5), 0., 0., math.sqrt(.5))      # the CAD frame, turned into the dock frame
    for name, colour in COLOURS.items():
        spec.add_mesh(name=f"dock_{name}", file=str(PARTS / f"{name}.stl"), scale=(.001,) * 3)
        on_duck = name in ("mount", "tail")
        body = spec.body("trunk_base") if on_duck else spec.worldbody
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"dock_{name}", rgba=colour, contype=0, conaffinity=0,
                      pos=(-CAD_BACK, 0., -SEAT_Z if on_duck else 0.), quat=quarter, mass=0.)
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), TAG_ID, 8)
    cell = TAG_SIZE / 8
    for row, column in zip(*np.nonzero(marker == 0)):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(.0003, cell / 2, cell / 2), rgba=(.02, .02, .02, 1),
                                pos=TAG_POSITION + (.0003, (column - 3.5) * cell, (3.5 - row) * cell),
                                contype=0, conaffinity=0)
    spec.light("fill_light").castshadow = False
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    return spec.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sit_policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"))
    parser.add_argument("--stills", type=Path, nargs=2, metavar=("DOCKED", "AWAY"), help="also save two pictures")
    args = parser.parse_args()
    width, height = args.size

    duck, poses, docked = Duck(args.sit_policy), [], []

    def record(robot):
        if robot.k % EVERY == 0:
            poses.append(duck.data.qpos.copy())
            docked.append(duck.connected)

    result = run(args.seed, rest=5., duck=duck, on_step=record)
    print({k: v for k, v in result.items() if k != "events"})
    model = visual_model(width, height)
    names = [model.joint(i).name for i in range(model.njnt)]
    # Everything but the dock's springs, which the detailed scene doesn't have.
    where = np.concatenate([np.atleast_1d(duck.model.joint(n).qposadr[0] + np.arange(7 if i == 0 else 1))
                            for i, n in enumerate(names)])
    data = mujoco.MjData(model)

    def camera(azimuth, distance, elevation, look_at):
        view = mujoco.MjvCamera()
        view.azimuth, view.distance, view.elevation = azimuth, distance, elevation
        view.lookat[:] = look_at
        return view

    with mujoco.Renderer(model, height, width) as renderer:
        def picture(pose, view):
            data.qpos[:] = pose[where]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, view)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
            return renderer.render()

        if args.stills:
            last = len(docked) - 1 - docked[::-1].index(True)
            for path, pose, view in ((args.stills[0], poses[last - 10], camera(125., .62, -22., (-.04, 0., .11))),
                                     (args.stills[1], poses[-1], camera(130., .95, -20., (.13, 0., .1)))):
                cv2.imwrite(str(path), picture(pose, view)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        view = camera(115., 1.02, -20., (.24, 0., .11))
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(args.output)], stdin=subprocess.PIPE)
        for pose in poses:
            ffmpeg.stdin.write(picture(pose, view).tobytes())
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
