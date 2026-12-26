"""Dock the real WonderDuck, or take it out of the dock. Runs on the robot itself.

    python3 wonderdock.py tag          # Moves nothing. Prints where it thinks it stands, from the dock's tag.
    python3 wonderdock.py calibrate    # Sits down and stands up a few times on open floor and measures the move.
    python3 wonderdock.py dock         # Finds the dock, lines up, sits in, and checks that it charges.
    python3 wonderdock.py charge       # Like dock, then waits until the battery is full and walks out.
    python3 wonderdock.py leave        # Stands up and walks out.

Ctrl-C stops it, and so does Stop in the robot's web page. See README.md in this folder for setup and safety.
"""

import argparse
from dataclasses import asdict, fields
import json
import math
from pathlib import Path
import signal
import sys

import numpy as np

from localize import rotate, wrap
from routine import Failed, Routine, Settings
from soccer.robot import MEDIA_SOCKET, ROBOT_SOCKET, Stop
from wonderduck_robot import WonderDuckRobot

# How the simulated duck's trunk moves when it sits down: forward, left, turning left. Settings() is made for this.
SIMULATED_SIT = np.array([-.0686, -.0012, math.radians(9.4)])


def load_settings(path):
    settings = json.loads(path.read_text()) if path.exists() else {}
    unknown = set(settings) - {f.name for f in fields(Settings)}
    if unknown:
        raise ValueError(f"{path} has unknown settings: {', '.join(sorted(unknown))}")
    return Settings(**settings)


def show_tag(robot, seconds):
    end = robot.time + seconds
    while robot.time < end:
        robot.tick()
        for _, sighting, _ in robot.sightings():
            x, y, heading = sighting.pose
            print(f"{sighting.distance:.2f} m from the tag; trunk {x:+.3f} m out, {y:+.3f} m to the side, "
                  f"heading {math.degrees(heading):+.0f} deg; fit error {sighting.error_px:.1f} px; "
                  f"battery {robot.volts:.2f} V")


def still(robot, routine, seconds=2.):
    """Where the tag is from the trunk, the heading and the voltage, averaged while the duck keeps still."""
    routine.wait(1.)
    tags, volts, end = [], [], robot.time + seconds
    while robot.time < end:
        robot.tick()
        for sighting in robot.sightings():
            routine.where.add(*sighting)
            tags.append(sighting[1].tag[:2])
        volts.append(robot.volts)
    if len(tags) < 5:
        raise Failed("the tag must stay in view: stand the duck 35 to 50 cm in front of the dock, facing it")
    return np.median(tags, 0), robot.odometry[2], float(np.median(volts))


def calibrate(robot, routine, path, times=5):
    moves, rises = [], []
    for i in range(times):
        tag, heading, volts = still(robot, routine)
        robot.sit()
        routine.wait_settled()
        seated_tag, seated_heading, seated_volts = still(robot, routine)
        robot.stand()
        routine.wait_settled()
        turned = wrap(seated_heading - heading)
        moves.append([*(tag - rotate(turned, seated_tag)), turned])
        rises.append(seated_volts - volts)
        print(f"{i + 1}: moved {moves[-1][0] * 1e3:+.0f} mm forward, {moves[-1][1] * 1e3:+.0f} mm left, "
              f"turned {math.degrees(moves[-1][2]):+.0f} deg, voltage {rises[-1]:+.2f} V")
        if i + 1 < times:                                   # each round turns and shifts it a little
            routine.go(.42, 0., math.pi)
            routine.halt()
    move, spread = np.mean(moves, 0), np.std(moves, 0)
    change = move - SIMULATED_SIT
    default, settings = Settings(), load_settings(path)
    settings.sit_x = round(float(default.sit_x - change[0]), 4)
    settings.sit_y = round(float(default.sit_y - change[1]), 4)
    settings.sit_heading = round(float(default.sit_heading - change[2]), 4)
    # Sitting draws less than standing, so the voltage rises a little even without a charger.
    settings.charge_rise = round(max(default.charge_rise, max(rises) + .04), 3)
    path.write_text(json.dumps(asdict(settings), indent=1) + "\n")
    print(f"Saved in {path}.")
    if abs(change[0]) > .03 or abs(change[1]) > .03 or abs(change[2]) > .35 or max(spread[:2]) > .01:
        print("Warning: this is far from the simulated move, or it varies a lot. Watch the first docking closely.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("tag", "calibrate", "dock", "charge", "leave"))
    parser.add_argument("--seconds", type=float, default=20., help="how long tag runs")
    parser.add_argument("--settings", type=Path, default=Path("wonderdock.json"))
    parser.add_argument("--log", type=Path, default=Path("wonderdock.log"))
    parser.add_argument("--robot-socket", default=ROBOT_SOCKET)
    parser.add_argument("--media-socket", default=MEDIA_SOCKET)
    args = parser.parse_args(argv)

    def quit_(*_):
        raise Stop("stopped by you")

    signal.signal(signal.SIGINT, quit_)
    signal.signal(signal.SIGTERM, quit_)
    robot = None
    try:
        settings = load_settings(args.settings)
        robot = WonderDuckRobot(args.robot_socket, args.media_socket, move=args.command != "tag", log=args.log)
        routine = Routine(robot, settings)
        if args.command == "tag":
            show_tag(robot, args.seconds)
        elif args.command == "calibrate":
            calibrate(robot, routine, args.settings)
        elif args.command == "leave":
            routine.leave()
        else:
            print(f"Charging, on attempt {routine.dock()}.")
            if args.command == "charge":
                routine.charge()
                routine.leave()
    except (Failed, Stop, OSError, ValueError) as reason:
        print(f"Stopped: {reason}", file=sys.stderr)
        return 1
    finally:
        if robot:
            robot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
