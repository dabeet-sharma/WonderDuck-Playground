"""Measure skating and racing over many random floors, batteries and delays, on CPU.

    uv run python -m mjlab_microduck.wonderduck.skating.evaluate skate --attempts 100
    uv run python -m mjlab_microduck.wonderduck.skating.evaluate race --races 40
    uv run python -m mjlab_microduck.wonderduck.skating.evaluate pass --races 40

Add ``--policy policies/skating/policy.onnx`` to test the trained policy.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np

from ..soccer.evaluate import wilson
from .gait import GaitCfg
from .race import draw_places, race
from .racer import RacerCfg
from .rink import CONTROL_DT, Rink
from .tune import drive

_rink, _gait = None, GaitCfg()
STRAIGHT = [(.6, 0., 0.), (6., 1., 0.), (2., 0., 0.)]
TURNING = [(.6, 0., 0.), (3., 1., 0.), (3., 1., 1.), (3., 1., -1.), (1., 1., 0.)]


def _start(ducks, policy=None):
    global _rink, _gait
    _rink, _gait = Rink(ducks), policy or GaitCfg()


def _skate(seed):
    rows, fell = drive(_rink, _gait, np.random.default_rng(seed), STRAIGHT)
    pushing = rows[round(3.6 / CONTROL_DT):round(6.6 / CONTROL_DT)]
    result = dict(seed=seed, straight_fell=fell, metres=round(float(rows[-1, 0]), 2),
                  speed=round(float(np.linalg.norm(np.diff(pushing[:, :2], axis=0), axis=1).mean()
                                    / CONTROL_DT), 3) if len(pushing) > 100 else None)
    rows, fell = drive(_rink, _gait, np.random.default_rng(seed + 500_000), TURNING)
    result["turning_fell"] = fell
    if not fell:
        steps = [round(t / CONTROL_DT) for t in (4.6, 6.6, 7.6, 9.6)]
        yaw = np.unwrap(rows[:, 2])
        result["turn_left"] = round(float((yaw[steps[1]] - yaw[steps[0]]) / 2), 3)
        result["turn_right"] = round(float((yaw[steps[3]] - yaw[steps[2]]) / 2), 3)
    return result


def _race(job):
    seed, aware = job
    return race(_rink, seed, gaits=[_gait] * len(aware), racers=[replace(RacerCfg(), aware=on) for on in aware],
                places=draw_places(seed, len(aware)))


def _pass(job):
    """A quick duck starts behind three that skate at reduced effort."""
    seed, aware = job
    slow = replace(RacerCfg(), effort=.55)
    racers = [slow, slow, slow, replace(RacerCfg(), aware=aware)]
    return race(_rink, seed, gaits=[_gait] * 4, racers=racers, places=[0, 1, 2, 3])


def rate(successes, total):
    return dict(count=successes, of=total, rate=round(successes / total, 3),
                interval_95=[round(v, 3) for v in wilson(successes, total)])


def middle(values):
    return dict(median=round(float(np.median(values)), 3),
                p10=round(float(np.percentile(values, 10)), 3),
                p90=round(float(np.percentile(values, 90)), 3)) if len(values) else None


def summarize_skating(results):
    n = len(results)
    return dict(
        straight_without_falling=rate(sum(not r["straight_fell"] for r in results), n),
        turning_without_falling=rate(sum(not r["turning_fell"] for r in results), n),
        speed=middle([r["speed"] for r in results if r["speed"] is not None]),
        turn_left=middle([r["turn_left"] for r in results if "turn_left" in r]),
        turn_right=middle([r["turn_right"] for r in results if "turn_right" in r]))


def summarize_races(results):
    ducks = sum(len(r["finish"]) for r in results)
    finished = [t for r in results for t in r["finish"] if t is not None]
    return dict(
        races=len(results), finished=rate(len(finished), ducks),
        fell=sum(o == "fell" for r in results for o in r["out"]),
        left_track=sum(o == "left the track" for r in results for o in r["out"]),
        winner_seconds=middle([min(t for t in r["finish"] if t is not None) for r in results
                               if any(t is not None for t in r["finish"])]),
        contacts_per_race=round(float(np.mean([r["contacts"] for r in results])), 2),
        passes_per_race=round(float(np.mean([len(r["passes"]) for r in results])), 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=("skate", "race", "pass"))
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--races", type=int, default=40)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--unaware", action="store_true",
                        help="race: all ducks ignore each other. pass: the quick duck does")
    parser.add_argument("--policy", help="a trained policy (ONNX) instead of the written gait")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--json", type=Path, help="Write the summary and every attempt here")
    args = parser.parse_args()
    ducks = 1 if args.test == "skate" else 4
    seeds = range(args.first_seed, args.first_seed + (args.attempts if ducks == 1 else args.races))
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(ducks, args.policy)) as pool:
        if args.test == "skate":
            results = list(pool.map(_skate, seeds))
            summary = summarize_skating(results)
        elif args.test == "race":
            results = list(pool.map(_race, [(seed, [not args.unaware] * 4) for seed in seeds]))
            summary = summarize_races(results)
        else:
            results = list(pool.map(_pass, [(seed, not args.unaware) for seed in seeds]))
            beaten = sum(r["ranking"].index(3) < r["ranking"].index(i) for r in results for i in range(3))
            summary = dict(slower_ducks_beaten=rate(beaten, 3 * len(results)),
                           quick_duck_wins=rate(sum(r["ranking"][0] == 3 for r in results), len(results)),
                           quick_duck_finishes=rate(sum(r["finish"][3] is not None for r in results),
                                                    len(results)), **summarize_races(results))
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(dict(summary=summary, attempts=results), indent=1) + "\n")


if __name__ == "__main__":
    main()
