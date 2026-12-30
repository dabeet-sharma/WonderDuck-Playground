"""Find the numbers in ``GaitCfg`` by trial and error in simulation (CMA-ES, on CPU).

    uv run python -m mjlab_microduck.wonderduck.skating.tune straight --output straight.json
    uv run python -m mjlab_microduck.wonderduck.skating.tune turns --start straight.json --output turns.json
    uv run python -m mjlab_microduck.wonderduck.skating.tune laps --start turns.json --output laps.json
    uv run python -m mjlab_microduck.wonderduck.skating.tune races --start laps.json --output races.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .gait import GaitCfg
from .policy import make_skater
from .race import RaceCfg, race
from .racer import RacerCfg
from .rink import CONTROL_DT, Conditions, Rink
from .skates import SkateCfg

RANGES = dict(
    frequency=(.8, 3.), spread=(-.15, .2), spread_size=(.05, .5), toe=(-.2, .2),
    toe_size=(.05, .45), toe_lead=(-1.2, 1.2),
    toe_boost=(0., 4.), spread_boost=(0., 4.), toe_fix=(-.5, 2.), height=(-.025, .004), bob=(-.01, .01),
    bob_lead=(-3.2, 3.2), forward=(-.01, .02), lean=(-.1, .25), sway=(-.012, .012),
    sway_lead=(-3.2, 3.2), foot_p=(-.05, .15), foot_d=(-.01, .02), ankle_p=(-1., 1.5),
    ankle_d=(-.1, .15), roll_p=(-.5, .5), roll_d=(-.05, .05), stagger=(-.025, .025),
    stagger_stroke=(-.025, .025), turn_yaw=(-.3, .3),
    turn_shift=(-.015, .015), turn_shift_lead=(-3.2, 3.2), turn_rock=(-.25, .25),
    turn_rock_lead=(-3.2, 3.2), turn_toe=(-.2, .2),
    turn_push=(-.8, .8), turn_lean=(-.2, .2), yaw_d=(-.4, .4), turn_rate=(.4, 2.),
)
RACER_RANGES = dict(
    lookahead=(.1, .8), lookahead_time=(0., 1.5), turn_gain=(.5, 4.), corner_rate=(.4, 1.4),
    brake_time=(0., 2.), corner_push=(.3, 1.), corner_worth=(0., 4.),
)
STEERING = ("stagger", "stagger_stroke", "turn_yaw", "turn_shift", "turn_shift_lead", "turn_rock",
            "turn_rock_lead", "turn_toe", "turn_push", "turn_lean", "turn_rate")

_rink = None


def _start(skates=SkateCfg(), ducks=1):
    global _rink
    _rink = Rink(ducks, skates=skates)


def drive(rink, cfg, rng, plan, on_step=None):
    """Follow ``plan``, a list of (seconds, push, turn). Returns one row per control step."""
    skater = make_skater(cfg, rink.home)
    skater.reset(rng.uniform(0, 2 * math.pi))
    rink.reset([(0., 0., 0.)], [Conditions.random(rng)], rng)
    rows = []
    for seconds, push, turn in plan:
        for _ in range(round(seconds / CONTROL_DT)):
            rink.step(skater.step(*rink.senses(0), push, turn))
            rate = rink.data.qvel[rink.root_v[0] + 5]
            rows.append((*rink.pose(0), *rink.velocity(0), rate, rink.upright(0), push, turn))
            if on_step:
                on_step(rink)
            if rink.fallen(0):
                return np.array(rows), True
    return np.array(rows), False


def score(job):
    gait, racer, seed, stage = job
    cfg = GaitCfg(**gait)
    rng = np.random.default_rng(seed)
    if stage in ("laps", "races"):
        count, tilt = _rink.ducks, []
        course = RaceCfg(laps=100, seconds=25.)
        result = race(_rink, seed, course, [cfg] * count, [RacerCfg(**racer)] * count,
                      places=[(seed + i) % 4 for i in range(count)],
                      on_step=lambda rink, info: tilt.append(1 - rink.upright(0)))
        speed = (np.mean(result["metres"]) + .5) / course.seconds
        lost = np.mean([bool(reason) for reason in result["out"]])
        return 3 * speed - 3 * lost - .1 * result["contacts"] - 2 * np.mean(tilt)
    if stage == "straight":
        plan = [(.6, 0., 0.), (5.4, 1., 0.), (1., 0., 0.)]
    else:
        first = rng.choice((-1., 1.)) * rng.uniform(.4, 1.)
        plan = [(.4, 0., 0.), (2., 1., 0.), (2.5, 1., first), (2.5, 1., -first), (1.6, 1., 0.)]
    rows, fell = drive(_rink, cfg, rng, plan)
    total = sum(item[0] for item in plan)
    alive = len(rows) * CONTROL_DT / total
    x, y, yaw, vx, vy, rate, upright, push, turn = rows.T
    wobble = np.mean(1 - upright)
    if stage == "straight":
        # Distance made good along the starting direction, in m/s.
        return 2 * alive + 6 * x[-1] / total - abs(y[-1]) / total * 2 - 4 * wobble - fell
    # Enough speed to race, and a turn rate of 1.2 rad/s at full command.
    speed = np.sum(vx) * CONTROL_DT / total
    late = np.convolve(turn, np.ones(40) / 40)[:len(turn)]  # A turn takes most of a second.
    error = np.mean(np.minimum(np.abs(_smooth(rate, 40) - 1.2 * late), 1.2))
    return 2 * alive + 3 * min(speed, .8) - 6 * error - 4 * wobble - fell


def _smooth(values, window):
    padded = np.concatenate((np.full(window - 1, values[0]), values))
    return np.convolve(padded, np.ones(window) / window, "valid")


def tune(start, names, stage, *, generations, population, trials, sigma, workers, seed=0,
         skates=SkateCfg()):
    """Covariance matrix adaptation, in units of each parameter's allowed range.

    ``start`` holds the settings of the gait and of the racer. Yields improved ones.
    """
    ranges = {**{("gait", k): v for k, v in RANGES.items()},
              **{("racer", k): v for k, v in RACER_RANGES.items()}}
    low, high = np.array([ranges[name] for name in names]).T
    mean = np.clip((np.array([start[part][key] for part, key in names]) - low) / (high - low), 0, 1)
    rng, size = np.random.default_rng(seed), len(names)
    parents = population // 2
    weights = math.log(parents + .5) - np.log(np.arange(1, parents + 1))
    weights /= weights.sum()
    effective = 1 / np.sum(weights**2)
    c_sigma = (effective + 2) / (size + effective + 5)
    damping = 1 + 2 * max(0, math.sqrt((effective - 1) / (size + 1)) - 1) + c_sigma
    c_path = (4 + effective / size) / (size + 4 + 2 * effective / size)
    c_one = 2 / ((size + 1.3)**2 + effective)
    c_mean = min(1 - c_one, 2 * (effective - 2 + 1 / effective) / ((size + 2)**2 + effective))
    typical = math.sqrt(size) * (1 - 1 / (4 * size) + 1 / (21 * size**2))
    covariance, path, step_path = np.eye(size), np.zeros(size), np.zeros(size)

    def full(unit):
        values = {part: dict(settings) for part, settings in start.items()}
        for (part, key), value in zip(names, low + np.clip(unit, 0, 1) * (high - low)):
            values[part][key] = float(value)
        return values

    began = time.time()
    with ProcessPoolExecutor(workers, initializer=_start, initargs=(skates, 4 if stage == "races" else 1)) as pool:
        for generation in range(generations):
            scale, basis = np.linalg.eigh(covariance)
            scale = np.sqrt(np.maximum(scale, 1e-12))
            draws = rng.normal(size=(population, size)) * scale @ basis.T
            units = mean + sigma * draws
            # The same trials for the whole generation, new ones for the next.
            jobs = [(settings["gait"], settings["racer"], 1000 * generation + trial, stage)
                    for settings in map(full, units) for trial in range(trials)]
            scores = np.array(list(pool.map(score, jobs, chunksize=2))).reshape(population, trials)
            value = scores.mean(1) - .02 * np.sum(np.maximum(np.abs(units - .5) - .5, 0)**2, 1) * 100
            order = np.argsort(-value)[:parents]
            shift = weights @ draws[order]
            mean = mean + sigma * shift
            step_path = ((1 - c_sigma) * step_path + math.sqrt(c_sigma * (2 - c_sigma) * effective)
                         * (basis @ ((basis.T @ shift) / scale)))
            length = np.linalg.norm(step_path)
            steady = length / math.sqrt(1 - (1 - c_sigma)**(2 * generation + 2)) < (1.4 + 2 / (size + 1)) * typical
            path = (1 - c_path) * path + steady * math.sqrt(c_path * (2 - c_path) * effective) * shift
            covariance = ((1 - c_one - c_mean) * covariance + c_one * np.outer(path, path)
                          + c_mean * (draws[order].T * weights) @ draws[order])
            sigma *= math.exp(c_sigma / damping * (length / typical - 1))
            if generation % 5 == 0 or generation == generations - 1:
                print(f"{generation:4d} mean {value.mean():6.3f} best {value.max():6.3f} "
                      f"sigma {sigma:.3f} {time.time() - began:5.0f}s", flush=True)
                yield full(mean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("straight", "turns", "laps", "races"))
    parser.add_argument("--start", type=Path, help="JSON file from an earlier run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--sigma", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skates", default="{}", help="Changes to SkateCfg, as JSON")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    start = dict(gait=asdict(GaitCfg()), racer=asdict(RacerCfg()))
    if args.start:
        for part, settings in json.loads(args.start.read_text()).items():
            start[part].update(settings)
    names = [("gait", name) for name in RANGES if args.stage != "straight" or name not in STEERING]
    if args.stage in ("laps", "races"):
        names += [("racer", name) for name in RACER_RANGES]
    for settings in tune(start, names, args.stage, generations=args.generations,
                    population=args.population, trials=args.trials, sigma=args.sigma,
                    workers=args.workers, seed=args.seed,
                    skates=SkateCfg(**json.loads(args.skates))):
        args.output.write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
