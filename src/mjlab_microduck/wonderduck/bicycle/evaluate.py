"""Count how many random simulated rides stay upright.

Every ride changes the battery voltage, servo strength, weight, balance, grip,
bearing friction, delay and sensor errors.

    uv run python -m mjlab_microduck.wonderduck.bicycle.evaluate --output results.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .simulate import CONTROL_DT, BicycleSimulation

LEARN, RIDE = 0.003, 0.006  # side wheels' height above the floor, in metres
SETTLE = 3.0                # seconds before pace and side wheels are measured
SIMULATIONS = {}


@dataclass(frozen=True)
class Conditions:
    side_wheels: float | None  # height in metres, or None without them
    speed: float               # requested, m/s
    rolling_start: bool = False
    turn: float = 0.0          # rad/s, changing side every five seconds
    push: float = 0.0          # sideways shove in m/s, every two seconds, on a random side
    seconds: float = 10.0


RIDES = {
    "learning": Conditions(LEARN, 0.4),
    "riding": Conditions(RIDE, 0.5),
    "riding, turning": Conditions(RIDE, 0.5, turn=0.3),
    "riding, shoved": Conditions(RIDE, 0.5, push=0.2),
    "no side wheels": Conditions(None, 0.5, rolling_start=True),
    "no side wheels, slower": Conditions(None, 0.4, rolling_start=True),
    "no side wheels, shoved": Conditions(None, 0.5, rolling_start=True, push=0.1),
}


def ride(job):
    conditions, seed = job
    c, sim = conditions, SIMULATIONS[conditions.side_wheels]
    sim.reset(seed=seed, speed=c.speed if c.rolling_start else 0.0)
    shoves = np.random.default_rng(seed + 1)
    pace, turning, touching = [], [], []
    for step in range(round(c.seconds / CONTROL_DT)):
        side = 1 if int(step * CONTROL_DT / 5) % 2 == 0 else -1
        sim.command[:] = c.speed, 0.0, side * c.turn
        if c.push and step % 100 == 99:
            sim.push(c.push * shoves.choice((-1, 1)))
        sim.step()
        if sim.fallen():
            return {"upright": False, "time": (step + 1) * CONTROL_DT}
        if step * CONTROL_DT >= SETTLE:
            pace.append(sim.pace())
            turning.append(side * float(sim.data.qvel[5]))
            touching.append(sim.side_wheels_touch())
    return {"upright": True, "time": c.seconds, "pace": float(np.mean(pace)), "turning": float(np.mean(turning)),
            "side_wheels": float(np.mean(touching))}


def summary(rides):
    done = [r for r in rides if r["upright"]]
    middle = lambda key: round(float(np.median([r[key] for r in done])), 3) if done else None
    return {"rides": len(rides), "upright": len(done), "median_pace": middle("pace"),
            "median_turning": middle("turning"), "median_side_wheel_contact": middle("side_wheels"),
            "falls_after": sorted(round(r["time"], 2) for r in rides if not r["upright"])}


def evaluate(names, count, seed, workers):
    chosen = {name: RIDES[name] for name in names}
    # Loading the robot takes a few gigabytes for a moment, so do it once and share it.
    for conditions in chosen.values():
        if conditions.side_wheels not in SIMULATIONS:
            SIMULATIONS[conditions.side_wheels] = BicycleSimulation(side_wheel_gap=conditions.side_wheels)
    results = {}
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for name, conditions in chosen.items():
            rides = list(pool.map(ride, [(conditions, seed + i) for i in range(count)], chunksize=2))
            results[name] = {"conditions": asdict(conditions), **summary(rides)}
            print(f"{name}: {results[name]['upright']} of {count} upright", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=500_000)
    parser.add_argument("--rides", nargs="+", choices=RIDES, default=list(RIDES))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = {"first_seed": args.seed, "source": "simulation",
               "results": evaluate(args.rides, args.count, args.seed, args.workers)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
