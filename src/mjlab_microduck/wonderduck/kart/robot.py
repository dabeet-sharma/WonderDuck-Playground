"""Drive the go-kart on the real WonderDuck. Runs on the robot itself.

    python3 -m wonderduck.kart.robot watch           # Moves nothing. Prints what it sees.
    python3 -m wonderduck.kart.robot learn-home      # Learn a colour from the middle of the camera's view.
    python3 -m wonderduck.kart.robot install         # Put drive.onnx in the slot of the robot's sitting policy.
    python3 -m wonderduck.kart.robot seat            # Hold the duck up: its legs go into the driving pose.
    python3 -m wonderduck.kart.robot pedals          # Press the left pedal, the right one, then both.
    python3 -m wonderduck.kart.robot drive --pace .5
    python3 -m wonderduck.kart.robot stand           # Lift the duck out and hold it: its legs go back.
    python3 -m wonderduck.kart.robot uninstall       # Give the robot its own sitting policy back.

It uses Hiwonder's own services, as the soccer program does. The robot's software keeps running the legs; this program
only says how far each foot should press and where the head looks. If it stops for any reason, the control lease runs out
within a second and both feet come off the pedals, which brakes the kart.

`drive` moves nothing until the kart has stood untouched on the line for `--countdown` seconds with nothing close in
front. After `--seconds` of driving it slows down, takes both feet off the pedals and stays parked, ready to be lifted out.

Needs only numpy; see hardware/wonderkart/docs/first-drive.md. Tested against a stand-in, never on a robot.
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np

from ..soccer.robot import (
    BLIND_LIMIT, CONTROL_DT, LEASE_REFRESH, MEDIA_SOCKET, ROBOT_SOCKET, STATE_TIMEOUT, Connection, Senses, Steering, Stop,
    rotation_matrix,
)
from ..soccer.vision import CameraModel, Colour, View, learn_colour
from .driver import Command, Driver, DriverCfg
from .track import KartVision, TrackColours

TRUNK_HEIGHT = .0915               # above the floor, when the duck sits in the kart
START_LIMIT = 30.                  # s to wait for the line, a free track and hands off the kart
SLOT = "sitstand"
LEARN = {"learn-home": "home", "learn-passing": "passing", "learn-plate": "plate"}


def seated_view(state):
    """Where the camera is. The robot's own height comes from its feet, which are off the floor here."""
    trunk = rotation_matrix(state["imu"]["quat"])
    yaw = math.atan2(trunk[1, 0], trunk[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    level = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) @ trunk
    camera = state["frames"]["camera"]
    position = level @ np.asarray(camera["pos"], dtype=float) + (0., 0., TRUNK_HEIGHT)
    return View(level @ rotation_matrix(camera["quat"]), position)


def turn_rate(state):
    """How fast the duck turns about the vertical, from its gyro."""
    return float((rotation_matrix(state["imu"]["quat"]) @ np.asarray(state["imu"]["gyro"], dtype=float))[2])


class KartSenses(Senses):
    vision_type, view_of = KartVision, staticmethod(seated_view)


class Pedals(Steering):
    """The control lease, with both feet and the head as its commands."""

    def press(self, command):
        now = time.monotonic()
        if now - self.refreshed > LEASE_REFRESH:
            self._lease("refresh")
            self.refreshed = now
        # drive.onnx reads the body command as the two pedals; see pose.py.
        self.link.notify("robot.pose", dict(z=0., roll=float(command.left), pitch=float(command.right), active=True))
        self.link.notify("robot.head", dict(neck_pitch=0., head_pitch=float(command.head_pitch),
                                            head_yaw=float(command.head_yaw), head_roll=float(command.head_roll)))

    def toggle_seat(self):
        for _ in range(100):       # it refuses while it still settles
            reply = self.link.request("robot.do", {"skill": "sit_toggle"})
            if reply["accepted"]:
                return
            self.press(Command())
            time.sleep(.05)
        raise Stop(f"the legs did not move: {reply.get('reason')}")

    def close(self):
        """Both feet off the pedals, then give the lease back."""
        try:
            self.link.notify("robot.pose", dict(z=0., roll=0., pitch=0., active=False))
        except OSError:
            pass
        self.link.close()


def check_seated(state):
    if state["safety"]["fallen"] or state["safety"]["limp"]:
        raise Stop("the duck has tipped over or gone limp")
    if state["policy"] != "sit":
        raise Stop("the duck is not in its driving pose; run `seat` first")
    if rotation_matrix(state["imu"]["quat"])[2, 2] < math.cos(math.radians(22)):
        raise Stop("the kart is tilted")


def slot_file(link):
    """The file in the sitting slot, or None for the robot's own."""
    for slot in link.request("robot.policies")["slots"]:
        if slot["slot"] == SLOT:
            if slot.get("error"):
                raise Stop(f"the robot could not load it: {slot['error']}")
            return slot.get("path") if slot.get("overridden") else None
    raise Stop("this robot's software has no slot for a sitting policy")


def change_policy(args, path):
    """Load a policy into the sitting slot, or give the robot its own back. The robot remembers this over restarts."""
    if path is not None and not path.is_file():
        raise Stop(f"{path} does not exist")
    link = Connection(args.robot_socket, timeout=10.)
    try:
        wanted = None if path is None else str(path.resolve())
        reply = link.request("robot.loadPolicy", dict(slot=SLOT, **({} if wanted is None else dict(path=wanted))))
        if not reply["accepted"]:
            raise Stop(f"the robot refused it: {reply.get('reason')}")
        deadline = time.monotonic() + args.patience
        while slot_file(link) != wanted:
            if time.monotonic() > deadline:
                raise Stop("the robot has not changed the policy yet; it waits until the duck stands still")
            time.sleep(.5)
    finally:
        link.close()
    print("The duck will now sit down as if in the kart. Run `uninstall` before it sits anywhere else."
          if wanted else "The robot's own sitting policy is back.")


def move_legs(args, seat):
    link = Connection(args.robot_socket)
    try:
        if seat and slot_file(link) is None:
            raise Stop("run `install` first; the robot's own way of sitting does not fit the kart")
    finally:
        link.close()
    pedals = Pedals(args.robot_socket)
    try:
        link = pedals.link
        state = first_state(args.robot_socket)
        if (state["policy"] == "sit") == seat:
            print("The legs are already there.")
            return
        for left in range(args.countdown, 0, -1):
            print(f"Hold the duck up with its legs free. They move in {left} s.", flush=True)
            for _ in range(10):
                pedals.press(Command())
                time.sleep(.1)
        pedals.toggle_seat()
    finally:
        pedals.close()
    print("Set the duck in the kart and close the strap." if seat else "Set the duck on its feet.")


def first_state(path):
    link = Connection(path)
    try:
        link.request("robot.subscribe", {"hz": 50})
        for _ in range(50):
            message = link.read()
            if message.get("method") == "robot.state":
                return message["params"]
    finally:
        link.close()
    raise Stop("no state from the robot")


def try_pedals(args):
    """For the kart's learn button, and to watch the feet with the wheels off the floor."""
    pedals = Pedals(args.robot_socket)
    try:
        check_seated(first_state(args.robot_socket))
        for name, command in (("left", Command(1., 0.)), ("right", Command(0., 1.)), ("both", Command(1., 1.))):
            print(f"Pressing {name}.", flush=True)
            for wanted, seconds in ((command, args.hold), (Command(), 1.)):
                began = time.monotonic()
                while time.monotonic() - began < seconds:
                    pedals.press(wanted)
                    time.sleep(CONTROL_DT)
    finally:
        pedals.close()


def drive(senses, pedals=None, seconds=60., pace=.5, report=print, calm=1.):
    """Wait until everything is in order, follow the track for `seconds`, stop and park. Without `pedals` nothing moves.

    Returns why it ended. Both feet are off the pedals by then."""
    driver = Driver(DriverCfg(pace=pace, calm=max(calm, 1.)))
    senses.wait()
    began, last, next_report, lines, karts = time.monotonic(), None, 0., ((), ()), ()
    left_at, mode = None, ""
    while True:
        now = time.monotonic()
        if not pedals and now - began > seconds:
            return "out of time"
        if pedals and driver.phase == "waiting" and now - began > START_LIMIT:
            raise Stop(f"it never set off: {mode}")
        if left_at is None and driver.phase == "driving":
            left_at = now
        if left_at is not None and now - left_at > seconds:
            driver.finish()        # does nothing if it is already stopping or parked
        if pedals and driver.phase == "parked":
            pedals.press(Command())
            if driver.gave_up:
                raise Stop("it lost the line, and parked with both feet off the pedals")
            return "parked, with both feet off the pedals. Switch the kart off, open the strap and lift the duck out"
        state_time, state = senses.state()
        if now - state_time > STATE_TIMEOUT:
            raise Stop("the robot's state stopped arriving")
        if now - senses.image_time > BLIND_LIMIT:
            raise Stop("no camera images")
        if pedals:
            check_seated(state)
        if state_time != last:
            driver.feel(state_time, turn_rate(state))
            last = state_time
        for taken, lines, karts in senses.take_images():
            driver.see(taken, lines, karts)
        command = driver.act(state_time)
        mode = command.mode
        if pedals:
            pedals.press(command)
        else:
            driver.wheels[:] = 0.  # nothing moves, so don't imagine that it does
        if now >= next_report:
            ahead = "".join(f", kart at {x:.2f} {y:+.2f} m" for x, y in karts)
            report(f"{command.mode:26} home {len(lines[0]):4} passing {len(lines[1]):4} points{ahead}  "
                   f"left {command.left:.2f} right {command.right:.2f}")
            next_report = now + .5
        time.sleep(max(CONTROL_DT - (time.monotonic() - now), 0.))


def load_colours(path):
    colours = TrackColours()
    if path.exists():
        for name, value in json.loads(path.read_text()).items():
            setattr(colours, name, Colour(**value))
    colours.__post_init__()
    return colours


def teach(args, what):
    link = Connection(args.media_socket)
    try:
        vision = KartVision(CameraModel.from_video(link.request("media.video")))
        _, image = link.frame()
    finally:
        link.close()
    colours = load_colours(args.colours)
    setattr(colours, what, learn_colour(vision, image))
    args.colours.write_text(json.dumps(asdict(colours), indent=1) + "\n")
    print(f"Learned the colour of the {what} {'plate' if what == 'plate' else 'line'}; saved in {args.colours}.")
    hues = {name: math.degrees(math.atan2(c.v, c.u)) for name, c in vars(colours).items()}
    names = list(hues)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if abs((hues[a] - hues[b] + 180) % 360 - 180) < 30:
                print(f"Warning: {a} and {b} look alike. Use colours that differ more.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("watch", *LEARN, "install", "seat", "pedals", "drive", "stand", "uninstall"))
    parser.add_argument("--seconds", type=float, default=60., help="how long to drive before it stops and parks")
    parser.add_argument("--pace", type=float, default=.5, help="fraction of full speed, up to 1")
    parser.add_argument("--hold", type=float, default=2., help="seconds that `pedals` presses for")
    parser.add_argument("--policy", type=Path, default=Path("drive.onnx"))
    parser.add_argument("--colours", type=Path, default=Path("kart-colours.json"))
    parser.add_argument("--countdown", type=int, default=5,
                        help="seconds of warning before the legs move, and that the kart must stand untouched before it sets off")
    parser.add_argument("--patience", type=float, default=30., help="seconds to wait for a new policy")
    parser.add_argument("--robot-socket", default=ROBOT_SOCKET)
    parser.add_argument("--media-socket", default=MEDIA_SOCKET)
    args = parser.parse_args(argv)
    if not .2 <= args.pace <= 1.:
        parser.error("--pace must be between 0.2 and 1")

    def quit_(*_):
        raise Stop("stopped by you")

    signal.signal(signal.SIGINT, quit_)
    signal.signal(signal.SIGTERM, quit_)
    senses = pedals = None
    try:
        if args.command in LEARN:
            teach(args, LEARN[args.command])
        elif args.command in ("install", "uninstall"):
            change_policy(args, args.policy if args.command == "install" else None)
        elif args.command in ("seat", "stand"):
            move_legs(args, args.command == "seat")
        elif args.command == "pedals":
            try_pedals(args)
        else:
            senses = KartSenses(args.robot_socket, args.media_socket, load_colours(args.colours))
            senses.wait()
            if args.command == "drive":
                check_seated(senses.state()[1])
                pedals = Pedals(args.robot_socket)
            print("Stopped: " + drive(senses, pedals, args.seconds, args.pace, calm=args.countdown))
    except (Stop, OSError, ValueError) as reason:
        print(f"Stopped: {reason}", file=sys.stderr)
        return 1
    finally:
        if pedals:
            pedals.close()
        if senses:
            senses.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
