"""Test a trained skateboard policy: whole rides, each with another random robot.

    uv run python -m mjlab_microduck.wonderduck.skateboard.sessions policy.onnx --out result.json

This is not the simulator it was trained in. The duck stands on the board. It holds still,
pushes off, rides at the speed and turn rate it is asked for, brakes and holds still again.
A ride is safe only if it never falls or comes off. It is good if the duck also reaches at
least half the speed, stops in the end, and stands with both feet on the board before
and after the ride. ``score`` decides between checkpoints.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from . import session
from .simulate import CONTROL_DT, SkateSimulation

FIRST_SEED = 600000
TESTS = ("ordinary", "weak battery", "slippery floor", "shoves", "top speed")
FEET = ("left_foot_collision", "right_foot_collision")
STILL_S, BRAKE_S, AFTER_S = 1., 3., 1.5
PARTS = ("safe", "rode", "stopped", "stood", "good")


@lru_cache(maxsize=1)
def simulation():
    return SkateSimulation()


@lru_cache(maxsize=2)
def load(policy):
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(policy), options, providers=["CPUExecutionProvider"])


def plan(test, rng):
    """How long to ride, how fast and how much to turn."""
    ride_s = rng.uniform(6., 9.)
    speed = rng.choice((-1., 1.)) * (session.TOP_SPEED if test == "top speed" else
                                     rng.uniform(session.LEAST_SPEED, session.TOP_SPEED))
    return ride_s, speed, rng.uniform(-1., 1.) * abs(speed) * session.MAX_CURVATURE


def run(job, on_step=None):
    policy, test, seed = job
    sim, network, rng = simulation(), load(policy), np.random.default_rng(seed)
    ride_s, speed, turn = plan(test, rng)
    sim.reset(rng=rng)
    model, data = sim.model, sim.data
    if test == "weak battery":
        sim.motor.model.actuator.vin = 6.6
    if test == "slippery floor":
        # The larger of two touching surfaces counts, so the soles have to be slippery too.
        for name in ("ground", *FEET):
            model.geom(name).friction[0] = .4
    action, velocity = np.zeros(14), np.zeros(14)
    speeds, turns, last, feet_down = [], [], [], []
    next_shove = rng.uniform(1., 2.)
    end = STILL_S + ride_s
    total = end + BRAKE_S + AFTER_S
    fell_during, why, before = None, None, sim.board_pose()[2]
    for step in range(round(total / CONTROL_DT)):
        clock = step * CONTROL_DT
        now = "before" if clock < STILL_S else "ride" if clock < end else "brake" if clock < end + BRAKE_S else "after"
        asked = (speed, turn, clock - STILL_S) if now == "ride" else (0., 0., 0.)
        observation = np.concatenate((
            sim.gyro(), sim.gravity(), data.qpos[sim.q] - sim.home, velocity, action,
            session.command(*asked))).astype(np.float32)
        velocity = data.qvel[sim.v].copy()  # The servos report their speed one step late.
        action = network.run(None, {network.get_inputs()[0].name: observation[None]})[0][0].astype(float)
        if test == "shoves" and clock >= next_shove:
            data.qvel[:2] += .1 * np.array((np.cos(angle := rng.uniform(0., 2 * np.pi)), np.sin(angle)))
            next_shove += rng.uniform(2., 4.)
        sim.step(sim.home + action)
        if on_step:
            on_step(sim, clock, now)

        heading = sim.board_pose()[2]
        turned = (heading - before + np.pi) % (2 * np.pi) - np.pi
        before = heading
        away = np.abs((data.xpos[sim.trunk] - data.xpos[sim.board]) @ data.xmat[sim.board].reshape(3, 3))
        touching = sim.touching_floor()
        # One foot may push or brake, but both on the floor means it came off.
        why = ("tipped over" if sim.gravity()[2] > -.6 else
               "part on the floor" if touching - set(FEET) else
               "both feet on the floor" if touching == set(FEET) else
               "left the board" if away[0] > session.MAX_ALONG or away[1] > session.MAX_ACROSS else None)
        if why:
            fell_during = now
            break
        if now == "ride" and clock > STILL_S + 3.:
            speeds.append(sim.board_speed())
            turns.append(turned / CONTROL_DT)
        if now in ("before", "after"):
            feet_down.append(bool(touching))
        if now == "after":
            last.append(abs(sim.board_speed()))
    reached = float(np.mean(speeds)) if speeds else 0.
    got = dict(safe=fell_during is None, rode=reached / speed >= .5, stopped=bool(last) and np.mean(last) < .05)
    got["stood"] = got["safe"] and np.mean(feet_down) < .1
    got["good"] = all(got.values())
    return dict(got, test=test, seed=seed, fell_during=fell_during, why=why, asked=speed, asked_turn=turn,
                speed=reached, turn=float(np.mean(turns)) if turns else 0.)


def summary(results):
    report = {}
    for test in dict.fromkeys(result["test"] for result in results):
        rows = [result for result in results if result["test"] == test]
        row = {part: sum(bool(r[part]) for r in rows) for part in PARTS}
        row["rides"] = len(rows)
        row["share_of_speed"] = round(float(np.mean([r["speed"] / r["asked"] for r in rows])), 3)
        row["turn_error"] = round(float(np.mean([abs(r["turn"] - r["asked_turn"]) for r in rows])), 3)
        falls = [r["fell_during"] for r in rows if r["fell_during"]]
        row["fell_during"] = {name: falls.count(name) for name in ("before", "ride", "brake", "after") if name in falls}
        whys = [f"{r['fell_during']}: {r['why']}" for r in rows if r["why"]]
        row["why"] = {why: whys.count(why) for why in sorted(set(whys))}
        report[test] = row
    return report


def score(report):
    """One number to pick a checkpoint by: good rides count twice, safe ones once."""
    rows = report.values()
    rides = sum(row["rides"] for row in rows)
    return (2 * sum(row["good"] for row in rows) + sum(row["safe"] for row in rows)) / (3 * rides)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policies", nargs="+", type=Path)
    parser.add_argument("--sessions", type=int, default=100, help="rides for each test")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    everything = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for policy in args.policies:
            jobs = [(policy, test, args.seed + i) for test in args.tests for i in range(args.sessions)]
            report = summary(list(pool.map(run, jobs, chunksize=4)))
            everything[policy.name] = dict(score=round(score(report), 4), tests=report)
            print(policy.name, json.dumps(everything[policy.name], indent=1), flush=True)
    best = max(everything, key=lambda name: everything[name]["score"])
    print("best:", best)
    if args.out:
        args.out.write_text(json.dumps(dict(best=best, seed=args.seed, policies=everything), indent=1) + "\n")


if __name__ == "__main__":
    main()
