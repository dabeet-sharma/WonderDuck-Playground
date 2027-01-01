#!/usr/bin/env python3
"""Make a WonderDuck angry while somebody is holding it off the ground.

This file and ``detector.json`` are all the robot needs: only the Python
standard library is used, so the code tested in simulation is the code that runs
on the robot. It talks to ``robotd`` over its local socket and changes nothing
in the robot's own software. See experiments/picked-up/README.md.
"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import socket
import sys
import time

SOCKET = "/run/robotd.sock"
SKILL = "tantrum"
# The same kicks behind an opening that first stops a walk and feels for the floor.
CAREFUL = "tantrum_careful"
SKILLS = (SKILL, CAREFUL)
# One pass of the skill. The runtime repeats it only while requests keep coming,
# so the legs stop about a second after this program dies.
SKILL_SECONDS = .8
LEFT, RIGHT = slice(0, 5), slice(10, 15)
MODES = {"stand": "stand", "walk": "walk", "velstand": "walk", SKILL: SKILL, CAREFUL: SKILL}


class LiftDetector:
    """Decide from servo and IMU readings whether the feet carry the robot.

    The WonderDuck has no foot sensors. Its servos sag under load, so the gap
    between commanded and measured leg angles shows what the legs are carrying.
    One small linear model per behaviour turns a short window into a score.
    """

    def __init__(self, model):
        self.modes = model["modes"]
        self.reset()

    def reset(self):
        self.lifted = False
        self.mode = None
        self.rows = deque()
        self.evidence = 0.
        self.score = None

    @staticmethod
    def row(state):
        gap = [target - joint for target, joint in zip(state["targets"], state["joints"])]
        speed = state["velocities"]
        left, right = gap[LEFT], gap[RIGHT]
        gravity = state["safety"]["gravity"]
        # The right leg's axes are mirrored.
        return ([(a - b) / 2 for a, b in zip(left, right)]
                + [abs(a + b) / 2 for a, b in zip(left, right)]
                + [(abs(a) + abs(b)) / 2 for a, b in zip(speed[LEFT], speed[RIGHT])]
                + [abs(value) for value in state["imu"]["gyro"]] + [gravity[2]])

    def features(self):
        count = len(self.rows)
        columns = list(zip(*self.rows))
        means = [sum(column) / count for column in columns]
        spread = [math.sqrt(sum((value - mean) ** 2 for value in column) / count)
                  for column, mean in zip(columns[:5], means)]
        return means + spread

    def update(self, state):
        """Take one 50 Hz state frame and return whether the robot is lifted."""
        mode = MODES.get(state["policy"])
        if mode != self.mode:
            # Readings from another behaviour say nothing about this one.
            self.mode = mode
            self.rows = deque(maxlen=self.modes[mode]["window"] if mode else None)
            self.evidence = 0.
            self.score = None
        if mode is None or state["safety"]["fallen"]:
            self.rows.clear()
            self.evidence = 0.
            self.score = None
            return self.lifted
        if len(state["velocities"]) != 15 or not state.get("imu"):
            raise ValueError("The robot is not publishing joint velocities and IMU readings")
        self.rows.append(self.row(state))
        if len(self.rows) < self.rows.maxlen:
            return self.lifted
        part = self.modes[mode]
        self.score = part["bias"] + sum(
            weight * (value - mean) / scale for weight, value, mean, scale
            in zip(part["weights"], self.features(), part["mean"], part["scale"]))
        vote = max(-1., min(1., self.score / 4.))
        self.evidence = max(-1., min(1., self.evidence + vote / part["ticks"]))
        if self.evidence >= part["up"]:
            self.lifted = True
        elif self.evidence <= part["down"]:
            self.lifted = False
        return self.lifted


class AngryDuck:
    """Turn "lifted" into a mood, and the mood into robot commands."""

    KICK_DELAY = {SKILL: .35, CAREFUL: .1}  # snap and shout first; the careful skill waits by itself
    STEADY = 1.            # seconds of standing after which kicking at once is safe
    OPENING = .9           # seconds for which the careful skill is trusted to feel for the floor itself
    MAX_TANTRUM = 10.      # then sulk, so the servos can rest
    SULK_EVERY = (2.5, 5.)
    TIPPED = 1.            # limp on its side, in a hand or on the floor: it cannot tell

    def __init__(self, model, *, sound="mouth", kicks=True, seed=None):
        self.detector = LiftDetector(model)
        self.sound, self.kicks = sound, kicks
        self.random = random.Random(seed)
        self.mood = "calm"
        self.since = self.next_sound = self.next_kick = 0.
        self.tipped_at = None
        self.stood_since = None
        self.skill = CAREFUL

    def _enter(self, mood, now):
        self.mood, self.since = mood, now

    def _shout(self, now, low, high):
        if now < self.next_sound:
            return []
        self.next_sound = now + self.random.uniform(low, high)
        return [("robot.sound", {"tag": self.sound})]

    def update(self, state):
        """Return the (method, params) commands to send for this frame."""
        now = state["t"]
        lifted = self.detector.update(state)
        fallen = state["safety"]["fallen"]
        self.tipped_at = (self.tipped_at if self.tipped_at is not None else now) if fallen else None
        if lifted and fallen and now - self.tipped_at > self.TIPPED:
            self.detector.reset()
            lifted = False
        if not lifted and self.mood == "mad" and self.skill == CAREFUL and now - self.since < self.OPENING:
            # Its legs stand and then hold still at first, which says nothing about a lift.
            lifted = self.detector.lifted = True
            self.detector.evidence = 1.
        if state["policy"] == "stand":
            self.stood_since = now if self.stood_since is None else self.stood_since
        elif state["policy"] not in SKILLS:
            self.stood_since = None
        commands = []
        if lifted and self.mood == "calm":
            self._enter("mad", now)
            # A mistaken tantrum trips a robot that walks, so only one that stood gets the quick one.
            steady = self.stood_since is not None and now - self.stood_since >= self.STEADY
            self.skill = SKILL if steady else CAREFUL
            self.next_sound, self.next_kick = now, now + self.KICK_DELAY[self.skill]
        elif not lifted and self.mood != "calm":
            # Stop only a tantrum that is ours: robot.stop also takes control
            # away from a gamepad or the web page.
            if state["policy"] in SKILLS:
                commands.append(("robot.stop", {}))
            commands.append(("robot.mouth", {"open": 0.}))
            self._enter("calm", now)
        if self.mood == "mad":
            age = now - self.since
            snap = .5 - .5 * math.cos(math.tau * 3.2 * age)
            commands.append(("robot.mouth", {"open": round(snap, 3)}))
            commands += self._shout(now, .5, 1.1)
            if self.kicks and not fallen and now >= self.next_kick:
                self.next_kick = now + .1
                commands.append(("robot.do", {"skill": self.skill}))
            if age > self.MAX_TANTRUM:
                self._enter("sulking", now)
                self.next_sound = now + self.SULK_EVERY[0]
                commands.append(("robot.mouth", {"open": 0.}))
        elif self.mood == "sulking":
            commands += self._shout(now, *self.SULK_EVERY)
        return commands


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
        connection.settimeout(5.)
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
        """Send without waiting. A frequent request must not delay the next frame."""
        self._send(self.commands, {"method": method, "params": params})

    def states(self):
        self._send(self.stream, {"id": 1, "method": "robot.subscribe", "params": {"hz": 50}})
        for line in self.frames:
            message = json.loads(line)
            if message.get("method") == "robot.state":
                yield message["params"]


def install(robot, folder):
    """Register both tantrum skills with the running robot."""
    for name in SKILLS:
        skill = (Path(folder) / f"{name}.onnx").resolve(strict=True)
        result = robot.ask("robot.setSkill", {"name": name, "path": str(skill), "duration": SKILL_SECONDS,
                                              "chain": True, "action_scale": 1.})
        print(json.dumps(result, ensure_ascii=False))


def watch(robot, duck, dry_run):
    mood = None
    try:
        for state in robot.states():
            commands = duck.update(state)
            if dry_run:
                score = duck.detector.score
                print(f"\r{state['policy']:>10}  {'LIFTED' if duck.detector.lifted else 'ground'}  score "
                      + ("   -  " if score is None else f"{score:6.1f}"), end="", flush=True)
                continue
            for method, params in commands:
                robot.tell(method, params)
            if duck.mood != mood:
                mood = duck.mood
                print(f"{time.strftime('%H:%M:%S')} {mood}", flush=True)
    finally:
        if not dry_run and duck.mood != "calm":
            robot.tell("robot.stop", {})
            robot.tell("robot.mouth", {"open": 0.})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", default=SOCKET)
    parser.add_argument("--detector", type=Path, default=Path(__file__).with_name("detector.json"))
    parser.add_argument("--install", type=Path, metavar="FOLDER",
                        help="register the two kicking skills in this folder with the robot, then exit")
    parser.add_argument("--dry-run", action="store_true", help="only print what the detector sees")
    parser.add_argument("--no-kicks", action="store_true", help="shout and snap, but keep the legs still")
    parser.add_argument("--sound", default="mouth", choices=("mouth", "alarm", "chirp", "inquire"))
    args = parser.parse_args()
    robot = Robot(args.socket)
    if args.install:
        install(robot, args.install)
        return
    duck = AngryDuck(json.loads(args.detector.read_text()), sound=args.sound, kicks=not args.no_kicks)
    try:
        watch(robot, duck, args.dry_run)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    sys.exit(main())
