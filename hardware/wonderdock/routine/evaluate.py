"""Score the docking routine over random starts, on CPU.

    uv run --with opencv-python-headless python hardware/wonderdock/routine/evaluate.py sitstand.onnx --attempts 100

Each run starts 0.4 to 1 m from the dock, up to 45 degrees off its axis and facing anywhere. It has docked when both
contacts touch, the voltage shows it, and they keep touching over a rest of --rest seconds. Breaks shorter than 0.2 s
count as touching, but are reported: the charge cutoff starts again after them by itself.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import cv2
import numpy as np

from dock_physics import Duck
from routine import Failed, Routine
from sim_robot import Errors, SimRobot

_duck = None


def _start(sit_policy):
    global _duck
    cv2.setNumThreads(1)
    _duck = Duck(sit_policy)


def run(seed, rest=20., errors=None, duck=None, on_step=None):
    duck = duck or _duck
    robot = SimRobot(duck, seed, errors, on_step=on_step)
    routine = Routine(robot)
    result = dict(seed=seed, start=np.round(duck.pose, 3).tolist(), attempts=0, held=0., left=False)
    try:
        result["attempts"] = routine.dock()
        result["outcome"], result["seconds"] = "docked", round(robot.time, 1)
        touching, force = [], []
        for _ in range(int(rest * 50)):
            routine.tick()
            touching.append(duck.connected)
            force.append(min(duck.contacts().values()))
        result["held"] = round(float(np.mean(touching)), 4)
        result["least_force_n"] = round(float(np.min(force)), 3)
        gap = longest = 0
        for on in touching:
            gap = 0 if on else gap + 1
            longest = max(longest, gap)
        result["longest_break_s"] = round(longest * .02, 2)
        if longest >= 10:
            result["outcome"] = "lost contact"
        routine.leave()
        result["left"] = bool(duck.pose[0] > .2 and duck.tilt < .3)
    except Failed as failure:
        result.setdefault("seconds", round(robot.time, 1))
        result["outcome" if "outcome" not in result else "leaving"] = str(failure)
    result["events"] = robot.events
    return result


def wilson(successes, total, z=1.96):
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(float(centre - spread), 3), round(float(centre + spread), 3)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sit_policy", type=Path, help="Hiwonder's sitstand.onnx")
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--rest", type=float, default=20.)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.attempts)
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(args.sit_policy,)) as pool:
        results = list(pool.map(run, seeds, [args.rest] * len(seeds)))
    docked = [r for r in results if r["outcome"] == "docked"]
    summary = dict(runs=len(results), docked=len(docked), docked_95=wilson(len(docked), len(results)),
                   outcomes=dict(Counter(r["outcome"] for r in results)),
                   on_attempt=dict(sorted(Counter(r["attempts"] for r in docked).items())),
                   docked_with_short_breaks=sum(r["longest_break_s"] > 0 for r in docked),
                   longest_break_s=max((r["longest_break_s"] for r in docked), default=None),
                   walked_out=sum(r["left"] for r in docked),
                   median_seconds=float(np.median([r["seconds"] for r in docked])) if docked else None)
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(dict(summary=summary, runs=results), indent=1) + "\n")


if __name__ == "__main__":
    main()
