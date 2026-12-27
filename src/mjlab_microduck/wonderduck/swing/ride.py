#!/usr/bin/env python3
"""Let a real WonderDuck swing for a while, stop it, and switch its servos off.

This file and the exported skill are all the robot needs: only the Python
standard library is used. It talks to ``robotd`` over its local socket and
changes nothing in the robot's own software. See experiments/swing/README.md.

The robot's software ends the swinging by itself. It pumps for the time given at
``--install``, then brakes and holds still, even if this program dies. This
program only starts it, watches, and goes limp at the end. Without that, the
standing policy would take over and kick about in the seat.
"""

import argparse
import json
import math
from pathlib import Path
import socket
import sys

SOCKET = "/run/robotd.sock"
SKILL = "swing"
BRAKING = f"{SKILL}:unwind"  # What the robot reports while it brakes and holds.
HOLD_S = 600.0   # Braking and then sitting still, until this program lets go.
READY_S = 1.0    # The servos need half a second to reach the home pose.
START_S = 8.0    # Longest wait for the skill to start.
STILL_RATE = 0.35  # rad/s of pitch. About 4 degrees of swing.
STILL_S = 2.0
BRAKE_S = 40.0   # Go limp after this long, still or not.


class Ride:
    """Turn state frames into commands: start, wait for the end, let go."""

    def __init__(self):
        self.stage = "starting"
        self.since = self.quiet = None
        self.requests = [(0.0, "robot.init", {}), (READY_S, "robot.enable", {"on": True})]
        self.largest = 0.0  # Fastest pitch, to report how hard it swung.

    def _enter(self, stage, now):
        self.stage, self.since = stage, now

    def update(self, state):
        """Return the (method, params) commands to send for this frame."""
        now, policy = state["t"], state["policy"]
        rate = abs(state["imu"]["gyro"][1]) if state.get("imu") else None
        if self.since is None:
            self.since = now
        age, commands = now - self.since, []
        if self.stage == "starting":
            if policy == SKILL:
                self._enter("swinging", now)
            elif age > START_S:
                self._enter("failed", now)
            else:
                while self.requests and age >= self.requests[0][0]:
                    commands.append(self.requests.pop(0)[1:])
                if not self.requests:
                    # Asked in every frame, so that the standing policy has no time to kick.
                    commands.append(("robot.do", {"skill": SKILL}))
        elif self.stage == "swinging":
            self.largest = max(self.largest, rate or 0.0)
            if policy == BRAKING:
                self._enter("stopping", now)
            elif policy != SKILL:
                self._enter("interrupted", now)
        elif self.stage == "stopping":
            if rate is None or rate > STILL_RATE:
                self.quiet = None
            elif self.quiet is None:
                self.quiet = now
            if policy != BRAKING or age > BRAKE_S or (self.quiet is not None and now - self.quiet > STILL_S):
                self._enter("done", now)
        return commands

    @property
    def finished(self):
        return self.stage in ("done", "failed", "interrupted")


class Robot:
    """The two ``robotd`` connections: one streams state, one sends commands."""

    def __init__(self, path):
        self.commands = self._connect(path)
        self.stream = self._connect(path)
        self.answers = self.commands.makefile("r", encoding="utf-8")
        self.frames = self.stream.makefile("r", encoding="utf-8")
        self.last_id = 0

    @staticmethod
    def _connect(path):
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        connection.settimeout(5.0)
        connection.connect(path)
        return connection

    @staticmethod
    def _send(connection, message):
        connection.sendall((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())

    def ask(self, method, params=None):
        self.last_id += 1
        self._send(self.commands, {"id": self.last_id, "method": method, "params": params or {}})
        for line in self.answers:
            answer = json.loads(line)
            if answer.get("id") == self.last_id:
                if answer.get("error"):
                    raise RuntimeError(f"{method}: {answer['error']['message']}")
                return answer.get("result")
        raise ConnectionError("robotd closed the connection")

    def tell(self, method, params):
        """Send without waiting for an answer."""
        self._send(self.commands, {"method": method, "params": params})

    def states(self):
        self._send(self.stream, {"id": 1, "method": "robot.subscribe", "params": {"hz": 50}})
        for line in self.frames:
            message = json.loads(line)
            if message.get("method") == "robot.state":
                yield message["params"]


def install(robot, skill, seconds):
    """Register the skill with the running robot. Its software then keeps the time."""
    skill = Path(skill).resolve(strict=True)
    result = robot.ask("robot.setSkill", dict(
        name=SKILL, path=str(skill), duration=seconds, command=[1.0, 0.0, 0.0], unwind=[0.0, 0.0, 0.0],
        unwind_s=HOLD_S, chain=False, action_scale=1.0, gain_ratio=1.0))
    print(json.dumps(result, ensure_ascii=False))
    return bool(result and result.get("accepted"))


def swing(robot):
    ride, stage = Ride(), None
    try:
        for state in robot.states():
            for method, params in ride.update(state):
                # The robot ignores everything but "do" if it is sent without waiting for an answer.
                (robot.tell if method == "robot.do" else robot.ask)(method, params)
            if ride.stage != stage:
                stage = ride.stage
                print(stage, flush=True)
            if ride.finished:
                break
    finally:
        # Also after Ctrl-C or an error. Going limp is safe in a seat, and the swing dies out.
        robot.ask("robot.relax")
    print(f"Fastest pitch: {ride.largest:.1f} rad/s")
    return 0 if stage == "done" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", default=SOCKET)
    parser.add_argument("--install", type=Path, metavar="SWING.ONNX",
                        help="register the swinging skill with the robot, then exit")
    parser.add_argument("--seconds", type=float, default=30.0, help="with --install: how long to pump")
    args = parser.parse_args()
    if not 2 <= args.seconds <= 120:
        parser.error("--seconds must be from 2 to 120")
    robot = Robot(args.socket)
    if args.install:
        return 0 if install(robot, args.install, args.seconds) else 1
    try:
        return swing(robot)
    except KeyboardInterrupt:
        print("stopped")
        return 1


if __name__ == "__main__":
    sys.exit(main())
