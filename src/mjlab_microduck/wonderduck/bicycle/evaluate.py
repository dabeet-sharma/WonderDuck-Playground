"""Count how many random simulated rides stay upright.

Every ride changes the battery voltage, servo strength, weight, balance, grip,
bearing friction, delay and sensor errors.

    uv run python -m mjlab_microduck.wonderduck.bicycle.evaluate --output results.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .rider import crank_phase
from .simulate import CONTROL_DT, BicycleSimulation

LEARN, RIDE = 0.003, 0.006  # side wheels' height above the floor, in metres
SETTLE = 3.0                # seconds before pace and side wheels are measured
STRAIGHT, WEAVE = 2.0, 4.0  # seconds before a figure eight or slalom, and for one left and right of the slalom
STANDING = 2.0, 6.0         # seconds of standing at the start of a trip, and of stopping and standing at its end
SIMULATIONS = {}


@dataclass(frozen=True)
class Conditions:
    side_wheels: float | None  # height in metres, or None without them
    speed: float               # requested, m/s
    rolling_start: bool = False
    turn: float = 0.0          # rad/s, changing side every five seconds
    push: float = 0.0          # sideways shove in m/s, every two seconds, on a random side
    seconds: float = 10.0
    course: str = "sides"      # how the turn changes: "sides", "eight" or "slalom"
    slope: float = 0.0         # degrees, downhill
    trip: bool = False         # stand for two seconds first, and stop for the last six


RIDES = {
    "learning": Conditions(LEARN, 0.4),
    "riding": Conditions(RIDE, 0.5),
    "riding, turning": Conditions(RIDE, 0.5, turn=0.3),
    "riding, shoved": Conditions(RIDE, 0.5, push=0.2),
    "start, ride and stop": Conditions(LEARN, 0.4, push=0.1, seconds=16.0, trip=True),
    "start, ride and stop, downhill": Conditions(LEARN, 0.4, seconds=16.0, slope=2.0, trip=True),
    "figure eight": Conditions(RIDE, 0.5, turn=0.8, seconds=STRAIGHT + 4 * math.pi / 0.8, course="eight"),
    "slalom": Conditions(RIDE, 0.5, turn=0.8, seconds=STRAIGHT + 4 * WEAVE, course="slalom"),
    "no side wheels": Conditions(None, 0.5, rolling_start=True),
    "no side wheels, slower": Conditions(None, 0.4, rolling_start=True),
    "no side wheels, shoved": Conditions(None, 0.5, rolling_start=True, push=0.1),
}


def turn_at(conditions, time):
    c, past = conditions, time - STRAIGHT
    if c.course == "sides":
        return c.turn if int(time / 5) % 2 == 0 else -c.turn
    if past < 0:
        return 0.0
    if c.course == "eight":
        return c.turn if past < 2 * math.pi / c.turn else -c.turn
    return c.turn * math.cos(2 * math.pi * past / WEAVE)


def gravity(slope):
    angle = math.radians(slope)
    return 9.81 * math.sin(angle), 0.0, -9.81 * math.cos(angle)


def ride(job):
    conditions, seed = job
    c, sim = conditions, SIMULATIONS[conditions.side_wheels]
    sim.reset(seed=seed, speed=c.speed if c.rolling_start else 0.0)
    shoves = np.random.default_rng(seed + 1)
    sim.model.opt.gravity[:] = gravity(c.slope)
    pace, touching = [], []
    path, heading, facing = [], [], 0.0  # where it is, and how far it turned beyond what was asked
    steps, stop = round(c.seconds / CONTROL_DT), c.seconds - STANDING[1]
    for step in range(steps):
        time = step * CONTROL_DT
        turn = turn_at(c, time)
        riding = not c.trip or STANDING[0] <= time < stop
        sim.command[:] = c.speed if riding else 0.0, 0.0, turn
        if c.push and step % 100 == 99:
            sim.push(c.push * shoves.choice((-1, 1)))
        sim.step()
        if sim.fallen():
            return {"upright": False, "time": (step + 1) * CONTROL_DT}
        rotation = sim.data.xmat[sim.trunk].reshape(3, 3)
        now = math.atan2(rotation[1, 0], rotation[0, 0])
        turned = math.remainder(now - facing, 2 * math.pi) - turn * CONTROL_DT
        heading.append((heading[-1] if heading else 0.0) + turned)
        facing = now
        path.append(sim.data.qpos[:2].copy())
        if riding and time >= SETTLE:
            pace.append(sim.pace())
            touching.append(sim.side_wheels_touch())
    path, at = np.array(path), lambda time: min(round(time / CONTROL_DT), steps) - 1
    result = {"upright": True, "time": c.seconds, "pace": float(np.mean(pace)), "side_wheels": float(np.mean(touching)),
              "veer": math.degrees(max(map(abs, heading))), "off_heading_at_end": math.degrees(abs(heading[-1]))}
    if c.course == "eight":
        result["finish_from_start"] = float(np.hypot(*(path[-1] - path[at(STRAIGHT)])))
    if c.trip:
        away = np.hypot(*(path - path[at(stop)]).T)
        result["stopping_distance"] = float(away[at(stop):].max())
        result["moved_before"] = float(np.hypot(*(path[:at(STANDING[0])] - path[0]).T).max())
        result["moved_after"] = float(np.hypot(*(path[at(stop + 2):] - path[at(stop + 2)]).T).max())
        result["off_level"] = math.degrees(math.acos(min(1.0, abs(math.sin(crank_phase(sim.data.qpos[sim.q]))))))
    return result


def summary(rides):
    done = [r for r in rides if r["upright"]]
    result = {"rides": len(rides), "upright": len(done),
              "falls_after": sorted(round(r["time"], 2) for r in rides if not r["upright"])}
    result["veered_over_60_degrees"] = sum(r["veer"] > 60 for r in done)
    for key in sorted({key for r in done for key in r} - {"upright", "time"}):
        values = [r[key] for r in done]
        result[f"median_{key}"] = round(float(np.median(values)), 3)
        result[f"worst_{key}"] = round(float(min(values) if key == "pace" else max(values)), 3)
    return result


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
    parser.add_argument("--seed", type=int, default=600_000)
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
