"""Film a ride in simulation, with the printed parts and the duck's detailed shell.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.bicycle.record bicycle.mp4

Needs ``ffmpeg``, 6 GB of memory for the detailed shell, and a few minutes
without a GPU.
"""

import argparse
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .evaluate import RIDE
from .model import (CRANK, FORK_OFFSET, JOINTS, REAR_HUB, SIDE_WHEEL_X, SIDE_WHEEL_Y, TRUNK_HEIGHT, add_bicycle,
                    steering_axis)
from .rider import pose
from .simulate import CONTROL_DT, BicycleSimulation

SCENE = Path(__file__).resolve().parents[1] / "robot/wonderduck/mujoco/scene_visual.xml"
PARTS = Path(__file__).resolve().parents[4] / "hardware/bicycle/print"
FPS = 25
SIZE = (1280, 720)
YELLOW, BLUE, BLACK, GREY = (0.91, 0.66, 0, 1), (0.12, 0.31, 0.55, 1), (0.1, 0.1, 0.11, 1), (0.79, 0.8, 0.82, 1)
SHOVES = {14.5: 0.2, 17.0: -0.2}  # time: sideways speed
START, STOP, SECONDS = 1.6, 19.0, 22.0


def about_y(angle):
    return np.array([math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0])


def part_places():
    """Each printed part: file, colour, the body that carries it, and its place in the trunk's frame.

    The places hold for an upright bicycle with the left pedal at the top.
    """
    upright, axle = np.array([1.0, 0, 0, 0]), np.array([math.sqrt(0.5), -math.sqrt(0.5), 0, 0])  # z onto y
    fork_point, direction = steering_axis()
    lean = about_y(-math.atan2(-direction[0], direction[2]))
    hub = np.array([REAR_HUB[0], 0.0, REAR_HUB[1]])
    floor = np.array([0.0, 0.0, -TRUNK_HEIGHT])
    forward = np.array([direction[2], 0.0, -direction[0]])
    front = fork_point + FORK_OFFSET * forward
    yield "frame_right", YELLOW, "bike_frame", floor, upright
    yield "frame_left", YELLOW, "bike_frame", floor, upright
    yield "saddle", BLACK, "bike_frame", floor + (0, 0, 0.111), upright
    yield "side_wheel_bar", GREY, "bike_frame", floor + (-0.094, 0, 0.050), upright
    yield "rear_wheel", BLUE, "bike_rear_wheel", hub, axle
    yield "tire", BLACK, "bike_rear_wheel", hub, axle
    yield "front_wheel", BLUE, "bike_front_wheel", front, axle
    yield "tire", BLACK, "bike_front_wheel", front, axle
    yield "fork", BLUE, "bike_fork", fork_point, lean
    yield "handlebar", YELLOW, "bike_fork", fork_point, lean
    yield "helmet", YELLOW, "bike_helmet", floor + (0.020, 0, 0.2732), upright
    for side, sign in (("left", 1), ("right", -1)):
        # The crank's x axis points to its pedal and its z axis points to the wheel.
        turn = np.zeros(4)
        mujoco.mju_mat2Quat(turn, np.array([[0, -1, 0], [0, 0, -sign], [sign, 0, 0]], float).ravel())
        yield "crank", GREY, "bike_rear_wheel", hub + (0, sign * 0.0212, 0), turn
        yield f"pedal_{side}", YELLOW, f"{side}_ankle", hub + (0, 0, sign * CRANK), upright
        wheel = np.array([SIDE_WHEEL_X, sign * (SIDE_WHEEL_Y - 0.003), -TRUNK_HEIGHT + 0.015 + RIDE])
        yield "side_wheel", BLACK, f"bike_{side}_side_wheel", wheel, axle * (1, sign, 1, 1)


def film_model():
    """The physics model again, with every detail of the duck and the printed parts drawn on it."""
    bare = mujoco.MjSpec.from_file(str(SCENE))
    add_bicycle(bare, side_wheel_gap=RIDE)
    model = bare.compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = 0, 0, 0, 1, 0, 0, 0
    for name, angle in zip(JOINTS, pose(0.0)):
        data.joint(name).qpos[0] = angle
    mujoco.mj_kinematics(model, data)

    spec = mujoco.MjSpec.from_file(str(SCENE))
    add_bicycle(spec, side_wheel_gap=RIDE)
    for geom in spec.geoms:
        if geom.name.startswith("bike_"):
            geom.rgba[3] = 0
    loaded = set()
    for name, colour, body, place, turn in part_places():
        if name not in loaded:
            mesh = spec.add_mesh(name=f"bike_{name}", file=str(PARTS / f"{name}.stl"), scale=[0.001] * 3)
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            loaded.add(name)
        inverse, origin, local, quaternion = np.zeros(4), np.zeros(3), np.zeros(3), np.zeros(4)
        mujoco.mju_negPose(origin, inverse, data.body(body).xpos, data.body(body).xquat)
        mujoco.mju_mulPose(local, quaternion, origin, inverse, np.asarray(place, float), np.asarray(turn, float))
        spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"bike_{name}", rgba=colour,
                                 pos=local, quat=quaternion, mass=0.0, contype=0, conaffinity=0, group=2)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = SIZE
    spec.visual.quality.shadowsize = 2048
    return spec.compile()


class Display:
    def __init__(self):
        self.model = film_model()
        self.model.light_castshadow[1:] = 0
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, SIZE[1], SIZE[0])
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self.camera = mujoco.MjvCamera()
        self.large, self.small = ImageFont.load_default(34), ImageFont.load_default(20)

    def picture(self, frame):
        for name, value in frame["joints"].items():
            self.data.joint(name).qpos[:] = value
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = [*frame["look"], 0.17]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = frame["view"]
        self.renderer.update_scene(self.data, self.camera)
        if frame["shove"]:
            self.draw_shove(frame["shove"])
        picture = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(picture)
        draw.text((40, 32), frame["caption"], font=self.large, fill=(255, 255, 255))
        draw.text((40, SIZE[1] - 48), "Simulation", font=self.small, fill=(200, 215, 225))
        return picture

    def draw_shove(self, side):
        scene, trunk = self.renderer.scene, self.data.body("trunk_base")
        sideways = trunk.xmat.reshape(3, 3)[:, 1] * side
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([1, 0.35, 0.2, 1], np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.012,
                             trunk.xpos - 0.20 * sideways + (0, 0, 0.02), trunk.xpos - 0.07 * sideways + (0, 0, 0.02))
        scene.ngeom += 1


def perform(seconds=SECONDS):
    """Wait with level pedals, ride off, turn left and right, take two shoves, stop, and stand still."""
    simulation = BicycleSimulation(side_wheel_gap=RIDE)
    simulation.reset(randomize=False, speed=0.0, phase=0.6)
    frames, look, model, data = [], np.zeros(2), simulation.model, simulation.data
    names = [model.joint(i).name for i in range(model.njnt)]
    for step in range(round(seconds / CONTROL_DT)):
        time = step * CONTROL_DT
        turn = 0.8 if 4 <= time < 8.5 else -0.8 if 8.5 <= time < 13 else 0.0
        simulation.command[:] = 0.5 if START <= time < STOP else 0.0, 0.0, turn
        shove = next((np.sign(v) for t, v in SHOVES.items() if t <= time < t + 0.5), 0)
        for start, speed in SHOVES.items():
            if step == round((start + 0.25) / CONTROL_DT):
                heading = data.xmat[simulation.trunk].reshape(3, 3)[:2, 1]
                data.qvel[:2] += speed * heading
        simulation.step()
        if simulation.fallen():
            raise RuntimeError(f"The bicycle fell over after {time:.1f} s")
        if step % round(1 / CONTROL_DT / FPS) == 0:
            look += 0.10 * (data.xpos[simulation.trunk][:2] - look)
            caption = ("Waiting with level pedals" if time < START else "Riding off" if time < 4 else
                       "Steering with its head" if time < 13.5 else "Shoved from the side" if time < STOP else
                       "Stopping, and standing still")
            frames.append({"joints": {n: data.joint(n).qpos.copy() for n in names}, "look": look.copy(),
                           "view": (0.74, 125.0 + 4.0 * time, -10.0), "shove": shove, "caption": caption})
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--still", type=float, nargs="+", help="Write pictures at these times instead of a video")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames, display = perform(), Display()
    if args.still:
        for time in args.still:
            display.picture(frames[round(time * FPS)]).save(args.output.with_stem(f"{args.output.stem}-{time:g}"))
        return
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
         str(args.output)], stdin=subprocess.PIPE)
    for frame in frames:
        encoder.stdin.write(display.picture(frame).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
