#!/usr/bin/env python3
"""Take a real WonderDuck through a whole swing ride, from the seat to its feet.

This file and the exported skill are all the robot needs: only the Python
standard library is used. It talks to ``robotd`` over its local socket and
changes nothing in the robot's own software. See experiments/swing/README.md.

A person straps the duck in and lifts it off again, because it cannot reach its
seat or undo a strap. This program makes both safe. It starts only when the duck
hangs upright and still, and counts down first. After the ride the duck holds
still in its home pose. It stands up by itself only after you say that it is on
the floor, and only if its legs feel its weight.

The robot's software ends the swinging by itself: it pumps for the time given at
``--install``, brakes, lets the legs down and holds still, even if this program
dies. The standing policy must never run in the seat, where it would kick about.
"""

import argparse
from collections import deque
import json
from pathlib import Path
import queue
import signal
import socket
import sys
import threading
import time

SOCKET = "/run/robotd.sock"
SKILL, STOP_SKILL = "swing", "swing-stop"
BRAKING = (f"{SKILL}:unwind", STOP_SKILL)  # What the robot reports while it brakes and holds.
HOLD_S = 86400.0  # Holding still after a ride, if this program is not there to end it.
FIRM_S = 1.0      # The servos come on in the pose they hang in, or take half a second to reach the home pose.
COUNTDOWN_S = 5
READY_S = 60.0    # Longest wait for the duck to hang still.
START_S = 3.0     # Longest wait for the skill to start.
STOP_S = 30.0     # The skill itself stops braking after 25 s.
WATCH_S = 1.0     # "Still" and "standing" are judged over this long.
STILL_RATE = 0.5  # rad/s about any axis. A swing of 5 degrees each way turns this fast.
WILD_RATE = 4.0   # rad/s of rolling or turning. Clean simulated rides stay below 2.5.
RELOAD_S = 3.0    # Time for the robot to load a changed skill.
DOWN_S = 1.5      # A swing never keeps the duck tipped over for this long.
UPRIGHT = -0.9    # The third part of gravity; -1 is exactly upright.
# The robot reports its joints in this order: five for the left leg, neck, head, mouth, right leg.
LEFT_HIP_PITCH, LEFT_KNEE, MOUTH, RIGHT_HIP_PITCH, RIGHT_KNEE = 2, 3, 9, 12, 13
# How far a hip and a knee together give way, in rad. In simulation that is 0.05 to 0.1 under the
# duck's weight. In the seat the legs hang: it stays below 0.01, and is negative in the home pose.
WEIGHT_SAG = 0.03

HELP = """The duck is holding still. Take your time:
  1. Steady the seat with one hand and undo the strap.
  2. Lift the duck off, stand it on the floor and keep a light hold of it.
  3. Press Enter. It then stands up by itself, and you can let go.
Or type  limp  and press Enter to switch its servos off, with the duck in your hands."""


class Ride:
    """Turn state frames into commands, from strapped in and limp to standing on the floor."""

    def __init__(self, finish=False):
        """``finish`` skips the ride, for a duck that an earlier run left holding still."""
        self.stage, self.since, self.now = "firming", None, None
        self.finish = finish
        self.recent = deque()   # Time, largest turning rate, upright and leg sag of the last second.
        self.countdown = None
        self.last = None        # The targets of the frame before.
        self.tipped = self.down = None  # Since when the duck lies down, and its legs are down.
        self.messages = []
        self.largest = 0.0      # Fastest pitch, to report how hard it swung.

    def _enter(self, stage, now, message=None):
        self.stage, self.since = stage, now
        if message:
            self.messages.append(message)

    def _hold(self, now, message):
        """Switch the policies off. The robot then holds its home pose with firm servos."""
        self._enter("holding", now, message + "\n" + HELP)
        return [("robot.enable", {"on": False})]

    def _limp(self, now, message):
        self._enter("limp", now, message)
        return [("robot.relax", {})]

    def _watch(self, state):
        """Remember the last second. Return whether the duck has been still, upright and on its feet."""
        now = state["t"]
        gap = [target - joint for target, joint in zip(state["targets"], state["joints"])]
        self.recent.append((now, max(map(abs, state["imu"]["gyro"])), state["safety"]["gravity"][2],
                            (gap[RIGHT_HIP_PITCH] - gap[LEFT_HIP_PITCH] + gap[RIGHT_KNEE] - gap[LEFT_KNEE]) / 2))
        while now - self.recent[0][0] > WATCH_S:
            self.recent.popleft()
        if now - self.recent[0][0] < WATCH_S - 0.1:
            return False, False, False
        _, rates, gravity, sag = zip(*self.recent)
        return max(rates) < STILL_RATE, max(gravity) < UPRIGHT, sum(sag) / len(sag) > WEIGHT_SAG

    def interrupt(self):
        """Ctrl-C: brake during a ride. The second time, or at any other moment, go limp."""
        if self.stage == "swinging":
            self._enter("stopping", self.now, "Stopping early. Press Ctrl-C again to go limp at once.")
            return [("robot.do", {"skill": STOP_SKILL})]
        return self._limp(self.now, "Limp.")

    def answer(self, line):
        """The person pressed Enter, perhaps after typing a word."""
        word = line.strip().lower()
        if self.stage != "holding":
            return []
        if word == "limp":
            return self._limp(self.now, "Limp.")
        if word not in ("", "stand"):
            self.messages.append("Press Enter, or type limp or stand.")
            return []
        still, upright, weight = self.standing
        if not upright:
            self.messages.append("The duck is not upright. Stand it on its feet, then press Enter.")
        elif not still and word != "stand":
            self.messages.append("The duck is still moving. Hold it still for a second, then press Enter.")
        elif not weight and word != "stand":
            self.messages.append("The legs do not feel the duck's weight. Stand it on the floor, then press Enter.\n"
                                 "If it does stand on the floor, type  stand  and press Enter.")
        else:
            self._enter("standing", self.now, "Standing up. Let go slowly.")
            return [("robot.enable", {"on": True})]
        return []

    def update(self, state):
        """Return the (method, params) commands to send for this frame."""
        now, policy, stage = state["t"], state["policy"], self.stage
        self.now = now
        if self.since is None:
            self.since = now
            if self.finish:
                return self._hold(now, "No ride this time.")
            # Switching the policies off first matters only if something left them on.
            return [("robot.enable", {"on": False}), ("robot.init", {})]
        if not state.get("imu"):
            return []
        still, upright, weight = self.standing = self._watch(state)
        self.last, last = state["targets"], self.last
        age = now - self.since
        roll_rate, pitch_rate, yaw_rate = map(abs, state["imu"]["gyro"])

        if stage == "firming":
            if age > FIRM_S:
                self._enter("waiting", now, "Servos on. Let the duck hang still, and keep hands and faces away.")
        elif stage == "waiting":
            if not (still and upright and not weight):
                if self.countdown is not None:
                    self.messages.append("The duck moved. Waiting for it to hang still.")
                self.countdown = None
                if age > READY_S:
                    reason = ("its legs feel the floor" if weight else
                              "it is not upright" if not upright else "it does not hang still")
                    return self._hold(now, f"Not starting: {reason}.")
            elif self.countdown is None:
                self.countdown = (now, COUNTDOWN_S)
                self.messages.append(f"Starting in {COUNTDOWN_S} s. Ctrl-C stops it.")
            elif now - self.countdown[0] >= COUNTDOWN_S:
                self._enter("starting", now)
                return [("robot.enable", {"on": True}), ("robot.do", {"skill": SKILL})]
        elif stage == "starting":
            if policy == SKILL:
                self._enter("swinging", now, "Swinging.")
            elif age > START_S:
                return self._hold(now, "The swinging skill did not start. Is it installed?")
            else:  # Asked in every frame, so that the standing policy has no time to kick.
                return [("robot.do", {"skill": SKILL})]
        elif stage in ("swinging", "stopping"):
            self.largest = max(self.largest, pitch_rate)
            self.tipped = (self.tipped or now) if state["safety"]["fallen"] else None
            if self.tipped is not None and now - self.tipped > DOWN_S:
                return self._limp(now, "The duck is lying down. Limp.")
            if policy in BRAKING and stage == "swinging":
                self._enter("stopping", now, "Braking.")
            elif policy not in (SKILL, *BRAKING):
                return self._hold(now, f"Something else took over ({policy}).")
            elif stage == "swinging" and max(roll_rate, yaw_rate) > WILD_RATE:
                self._enter("stopping", now, "The seat twists or tips. Stopping early.")
                return [("robot.do", {"skill": STOP_SKILL})]
            elif stage == "stopping" and policy == SKILL:
                if age > 0.5:  # The skill that stops early is not there.
                    return self._limp(now, "Could not brake. Limp.")
                return [("robot.do", {"skill": STOP_SKILL})]
            elif stage == "stopping":
                # The skill ends in the home pose and does not move from there.
                moved = max(abs(target - last) for index, (target, last)
                            in enumerate(zip(state["targets"], last)) if index != MOUTH)
                self.down = (self.down or now) if moved < 1e-4 else None
                if age > STOP_S or (self.down is not None and now - self.down > 0.5):
                    return self._hold(now, "The ride is over.")
        elif stage == "standing" and age > 2.0:
            if upright:
                self._enter("done", now, "The duck stands by itself.")
            elif age > 6.0:
                self._enter("done", now, "The duck does not stand upright. Help it up.")
        return []

    @property
    def finished(self):
        return self.stage in ("done", "limp")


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
    """Register the skill with the robot, once to ride and once to stop early."""
    skill = str(Path(skill).resolve(strict=True))
    same = dict(path=skill, unwind=[0.0, 0.0, 0.0], action_scale=1.0, gain_ratio=1.0)
    ride = dict(name=SKILL, duration=seconds, command=[1.0, 0.0, 0.0], unwind_s=HOLD_S, chain=False)
    # Only a skill that may repeat can take over from a running one.
    stop = dict(name=STOP_SKILL, duration=HOLD_S, command=[0.0, 0.0, 0.0], unwind_s=0.0, chain=True)
    # The robot reloads its skills after each change and skips a reload while one is running.
    for method, params in (("robot.setSkill", ride | same), ("robot.setSkill", stop | same),
                           ("robot.reloadPolicies", {})):
        result = robot.ask(method, params)
        print(params.get("name", "reload"), json.dumps(result, ensure_ascii=False))
        if not (result and result.get("accepted")):
            return False
        time.sleep(RELOAD_S)
    return True


def listen(lines):
    """Pass on what the person types without holding up the ride."""
    for line in sys.stdin:
        lines.put(line)


def swing(robot, ride=None, lines=None):
    ride, lines = ride or Ride(), lines or queue.Queue()
    # Losing the connection to this terminal must not end the ride halfway. Ctrl-C asks to stop.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    interrupted = []
    signal.signal(signal.SIGINT, lambda *_: interrupted.append(True))

    def send(commands):
        for method, params in commands:
            # The robot ignores everything but "do" if it is sent without waiting for an answer.
            (robot.tell if method == "robot.do" else robot.ask)(method, params)

    for state in robot.states():
        send(ride.update(state))
        while interrupted:
            interrupted.pop()
            send(ride.interrupt())
        while not lines.empty():
            send(ride.answer(lines.get()))
        while ride.messages:
            say(ride.messages.pop(0))
        if ride.finished:
            break
    say(f"Fastest pitch: {ride.largest:.1f} rad/s")
    return 0 if ride.stage == "done" else 1


def say(text):
    try:
        print(text, flush=True)
    except OSError:  # The terminal is gone. The ride goes on.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", default=SOCKET)
    parser.add_argument("--install", type=Path, metavar="SWING.ONNX",
                        help="register the swinging skill with the robot, then exit")
    parser.add_argument("--seconds", type=float, default=30.0, help="with --install: how long to pump")
    parser.add_argument("--finish", action="store_true",
                        help="skip the ride and only take the duck off, after a lost connection")
    args = parser.parse_args()
    if not 2 <= args.seconds <= 120:
        parser.error("--seconds must be from 2 to 120")
    robot = Robot(args.socket)
    if args.install:
        return 0 if install(robot, args.install, args.seconds) else 1
    lines = queue.Queue()
    threading.Thread(target=listen, args=(lines,), daemon=True).start()
    return swing(robot, Ride(finish=args.finish), lines)


if __name__ == "__main__":
    sys.exit(main())
