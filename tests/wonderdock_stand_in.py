"""A stand-in for the robot's software, to test the docking program without a robot.

It serves the same two sockets as the real one, in real time, from the physical simulation of the duck and the dock.

    python tests/wonderdock_stand_in.py sitstand.onnx dock leave --seed 3

runs commands of the docking program against it. It needs a computer that simulates faster than real time.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
ROUTINE = ROOT / "hardware/wonderdock/routine"
sys.path[:0] = [str(ROUTINE), str(ROOT / "src/mjlab_microduck/wonderduck"), str(ROOT / "tests")]

import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402

from soccer_stand_in import StandIn, quaternion               # noqa: E402

JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "head_pitch",
          "head_yaw", "head_roll", "mouth", "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
          "right_ankle")


class DockWorld:
    """The duck and the dock in MuJoCo, with the same errors as in the routine's own tests."""
    ball = (0., 0.)

    def __init__(self, sit_policy, seed, start=None):
        from dock_physics import Duck
        from sim_robot import SimRobot
        self.robot = SimRobot(Duck(sit_policy), seed, start=start)
        self.names = self.robot.duck.adapter.joint_names

    def step(self, command, head):
        self.robot.walk(*command)
        if self.robot.duck.policy == "walk":
            self.robot.look(head[1], -head[0])
        self.robot.tick()

    @property
    def fallen(self):
        return self.robot.fallen

    def trunk(self):
        duck = self.robot.duck
        return self.robot.tilt @ duck.data.xmat[duck.trunk].reshape(3, 3), duck.data.xpos[duck.trunk].copy()

    def camera(self):
        return np.eye(3), np.zeros(3)


class DockStandIn(StandIn):
    def _snapshot(self):
        robot, (rotation, origin) = self.world.robot, self.world.trunk()
        duck = robot.duck
        measured = dict(zip(self.world.names, duck.adapter.encoder_positions().tolist()))
        body = duck.data.xmat[robot.camera_body].reshape(3, 3) @ robot.mount
        label = "walk" if duck.policy == "walk" else "sit" if duck.sitting else "rise"
        return dict(camera=(body, duck.data.xpos[robot.camera_body].copy()), time=time.time(), state=dict(
            t_ns=time.monotonic_ns(), policy=label, safety=dict(fallen=bool(robot.fallen), limp=False),
            joints=[measured.get(n, 0.) for n in JOINTS],
            odom=dict(position=[*robot.odometry[:2].tolist(), float(origin[2])], yaw=float(robot.odometry[2])),
            imu=dict(gyro=[0.] * 3, quat=[float(v) for v in quaternion(rotation)])))

    def _other(self, link, method, params):
        with self.lock:
            robot = self.world.robot
            if method == "robot.health":
                return dict(healthy=True, battery=dict(volts=robot.volts, percent=50.))
            assert method == "robot.do" and params == {"skill": "sit_toggle"}
            if self.owner is not link:
                return dict(accepted=False, reason="not in control")
            if not robot.settled:
                return dict(accepted=False, reason="a scripted move is already running")
            robot.stand() if robot.duck.policy == "sit" else robot.sit()
            return dict(accepted=True)

    def _media(self, link, reader):
        from localize import CAMERA_AXES
        for line in reader:
            message = json.loads(line)
            picture = self.world.robot.picture
            camera = self.world.robot.finder.camera
            if message["method"] == "media.video":
                self._reply(link, message["id"], dict(width=camera.width, height=camera.height, rotate=camera.rotate,
                                                      intrinsics=dict(fx=camera.fx, fy=camera.fy, cx=camera.cx,
                                                                      cy=camera.cy, distortion=camera.distortion)))
                continue
            snapshot = self.snapshot
            body, position = snapshot["camera"]
            gray = picture.draw(body @ CAMERA_AXES, position, 0.)
            if gray is None:
                gray = picture.room
            image = np.full((camera.height, camera.width, 2), 128, np.uint8)
            image[..., 1] = gray
            self._reply(link, message["id"], dict(width=camera.width, height=camera.height, format="UYVY",
                                                  bytes=image.size, rotate=camera.rotate,
                                                  captured_at_unix_us=int(snapshot["time"] * 1e6)))
            link.sendall(image.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sit_policy")
    parser.add_argument("commands", nargs="+", help="run one after the other")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=float, nargs=3, metavar=("X", "Y", "DEGREES"), help="in the dock frame, m")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    start = args.start and (*args.start[:2], math.radians(args.start[2]))
    with tempfile.TemporaryDirectory() as folder:
        stand_in = DockStandIn(folder, DockWorld(args.sit_policy, args.seed, start))
        for command in args.commands:
            code = subprocess.run([sys.executable, str(ROUTINE / "wonderdock.py"), command, "--seconds", "3",
                                   "--robot-socket", str(stand_in.robot_path),
                                   "--media-socket", str(stand_in.media_path),
                                   "--settings", f"{folder}/settings.json", "--log", f"{folder}/log"],
                                  env={**os.environ, "PYTHONPATH": sys.path[1]}).returncode
            duck = stand_in.world.robot.duck
            x, y, heading = duck.pose
            print(f"After {command}: exit code {code}; the duck is at {x * 1e3:.0f}, {y * 1e3:.0f} mm, heading "
                  f"{math.degrees(heading):.0f} deg, {'charging' if duck.connected else 'not charging'}")
            if code:
                break
        steps = np.diff([entry[0] for entry in stand_in.log])
        print(f"Control steps took {np.mean(steps) * 1e3:.0f} ms on average; 20 is real time.")
        stand_in.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
