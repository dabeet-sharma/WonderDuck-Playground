"""Measure where short bursts of walking take the duck, and write steps.json for the routine's last few centimetres.

    uv run --with opencv-python-headless python hardware/wonderdock/routine/measure_steps.py sitstand.onnx
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from dock_physics import Duck
from localize import rotate, wrap
from sim_robot import SimRobot

COMMANDS = [(0, .05, 0), (0, -.05, 0), (0, .1, 0), (0, -.1, 0), (0, .2, 0), (0, -.2, 0), (.05, 0, 0), (-.05, 0, 0),
            (.1, 0, 0), (-.1, 0, 0), (0, 0, .4), (0, 0, -.4), (0, 0, .8), (0, 0, -.8)]
TICKS = (8, 12, 16, 20, 24, 28, 36, 44)
STILL = 45          # ticks of standing still afterwards


def _start(policy):
    global duck
    duck = Duck(policy)


def measure(job):
    command, ticks = job
    moves = []
    for seed in range(8):
        robot = SimRobot(duck, seed, start=(1., 0., 0.))
        for _ in range(30):
            robot.tick()
        for _ in range(3):
            before = duck.pose
            robot.walk(*command)
            for _ in range(ticks):
                robot.tick()
            robot.walk(0., 0., 0.)
            for _ in range(STILL):
                robot.tick()
            after = duck.pose
            moves.append([*rotate(-before[2], after[:2] - before[:2]), wrap(after[2] - before[2])])
    return dict(command=command, ticks=ticks, move=np.mean(moves, 0).round(4).tolist(), spread=np.std(moves, 0).round(4).tolist())


if __name__ == "__main__":
    with ProcessPoolExecutor(initializer=_start, initargs=(sys.argv[1],)) as pool:
        steps = list(pool.map(measure, [(c, n) for c in COMMANDS for n in TICKS]))
    # Keep bursts that move the duck, and that move it the same way every time.
    steps = [s for s in steps if np.hypot(*s["move"][:2]) + .1 * abs(s["move"][2]) > .008
             and max(s["spread"][:2]) < .006 and s["spread"][2] < .045]
    Path(__file__).with_name("steps.json").write_text(
        "[\n" + ",\n".join(json.dumps(s) for s in steps) + "\n]\n")
    print(len(steps), "steps kept")
