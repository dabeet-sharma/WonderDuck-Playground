"""Test a trained skateboard policy: whole sessions, each with another random robot.

    uv run python -m mjlab_microduck.wonderduck.skateboard.sessions policy.onnx --out result.json

This is not the simulator it was trained in. The duck starts beside the board, gets on,
rides at the speed and turn rate it is asked for, brakes, steps off and has to stand still
on the floor. A session is safe only if all of that works without a fall. ``safe`` is what
decides between checkpoints; the other numbers say which part went wrong.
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
from .board import DECK
from .simulate import CONTROL_DT, SkateSimulation

FIRST_SEED = 600000
TESTS = ("ordinary", "weak battery", "slippery floor", "shoves", "top speed")
FEET = ("left_foot_collision", "right_foot_collision")
PARTS = ("got_on", "rode", "braked", "got_off", "safe")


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
    ride_s = rng.uniform(4., 8.)
    speed = rng.choice((-1., 1.)) * (session.TOP_SPEED if test == "top speed" else
                                     rng.uniform(session.LEAST_SPEED, session.TOP_SPEED))
    return ride_s, speed, rng.uniform(-1., 1.) * abs(speed)


def run(job, on_step=None):
    policy, test, seed = job
    sim, network, rng = simulation(), load(policy), np.random.default_rng(seed)
    ride_s, speed, turn = plan(test, rng)
    sim.reset(rng=rng, beside=session.BESIDE)
    model, data = sim.model, sim.data
    if test == "weak battery":
        sim.motor.model.actuator.vin = 6.6
    if test == "slippery floor":
        # The larger of two touching surfaces counts, so the soles have to be slippery too.
        for name in ("ground", *FEET):
            model.geom(name).friction[0] = .4
    action, velocity = np.zeros(14), np.zeros(14)
    allowed, trunk = set(FEET), sim.trunk
    got = dict.fromkeys(PARTS, False)
    speeds, turns, clear, still = [], [], [], []
    next_shove = rng.uniform(1., 2.)
    ends = session.WAIT + session.GET_ON + ride_s, session.WAIT + session.GET_ON + ride_s + session.BRAKE
    fallen = None
    before = sim.board_pose()[2]
    for step in range(round(session.length(ride_s) / CONTROL_DT)):
        clock = step * CONTROL_DT
        now = session.STAGES[session.stage(clock, ride_s)]
        observation = np.concatenate((
            sim.gyro(), sim.gravity(), data.qpos[sim.q] - sim.home, velocity, action,
            session.command(clock, ride_s, speed, turn))).astype(np.float32)
        velocity = data.qvel[sim.v].copy()  # The servos report their speed one step late.
        action = network.run(None, {network.get_inputs()[0].name: observation[None]})[0][0].astype(float)
        if test == "shoves" and clock >= next_shove:
            data.qvel[:2] += .1 * np.array((np.cos(angle := rng.uniform(0., 2 * np.pi)), np.sin(angle)))
            next_shove += rng.uniform(2., 4.)
        sim.step(sim.home + action)
        if on_step:
            on_step(sim, clock, now)

        away = np.abs((data.xpos[trunk] - data.xpos[sim.board]) @ data.xmat[sim.board].reshape(3, 3))
        heading = sim.board_pose()[2]
        turned = (heading - before + np.pi) % (2 * np.pi) - np.pi
        before = heading
        touching = sim.touching_floor()
        if sim.gravity()[2] > -.6 or touching - allowed:
            fallen = now
            break
        # One foot may push or brake, but both on the floor means it came off.
        if now in ("ride", "brake") and (away[0] > session.MAX_ALONG or away[1] > session.MAX_ACROSS
                                         or touching == allowed):
            fallen = now
            break
        got["got_on"] |= now == "ride"
        got["rode"] |= now == "brake"
        if now == "ride" and clock > ends[0] - ride_s / 2:
            speeds.append(sim.board_speed())
            turns.append(turned / CONTROL_DT)
        if now == "step_off" and not got["braked"]:
            got["braked"] = abs(sim.board_speed()) < .08
        if now == "after" and clock > session.length(ride_s) - .5:
            clear.append(touching == allowed and off_the_board(sim))
            still.append(np.linalg.norm(data.qvel[:2]))
    got["got_off"] = fallen is None and bool(clear) and np.mean(clear) > .9 and max(still) < .1
    got["safe"] = got["got_on"] and got["rode"] and got["got_off"]
    return dict(got, test=test, seed=seed, fell_during=fallen, asked=speed, asked_turn=turn,
                speed=float(np.mean(speeds)) if speeds else 0., turn=float(np.mean(turns)) if turns else 0.)


def off_the_board(sim):
    """Neither sole is above the deck."""
    rotation, middle = sim.data.xmat[sim.board].reshape(3, 3), sim.data.xpos[sim.board]
    points = (np.concatenate([sim._sole(geom) for geom in sim.feet]) - middle) @ rotation
    return bool(((np.abs(points[:, 0]) > DECK[0] / 2) | (np.abs(points[:, 1]) > DECK[1] / 2)).all())


def summary(results):
    report = {}
    for test in dict.fromkeys(result["test"] for result in results):
        rows = [result for result in results if result["test"] == test]
        row = {part: sum(bool(r[part]) for r in rows) for part in PARTS}
        rode = [r for r in rows if r["rode"]]
        row["sessions"] = len(rows)
        row["share_of_speed"] = round(float(np.mean([r["speed"] / r["asked"] for r in rode])), 3) if rode else 0.
        row["turn_error"] = round(float(np.mean([abs(r["turn"] - r["asked_turn"]) for r in rode])), 3) if rode else None
        falls = [r["fell_during"] for r in rows if r["fell_during"]]
        row["fell_during"] = {name: falls.count(name) for name in session.STAGES if name in falls}
        report[test] = row
    return report


def score(report):
    """One number to pick a checkpoint by: safety first, then how much of the speed it reaches."""
    rows = report.values()
    safe = sum(row["safe"] for row in rows) / sum(row["sessions"] for row in rows)
    return safe + .1 * float(np.mean([min(max(row["share_of_speed"], 0.), 1.) for row in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policies", nargs="+", type=Path)
    parser.add_argument("--sessions", type=int, default=100, help="for each test")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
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
