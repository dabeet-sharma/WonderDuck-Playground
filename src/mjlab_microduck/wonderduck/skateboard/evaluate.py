"""Measure rides from random starts.

    uv run python -m mjlab_microduck.wonderduck.skateboard.evaluate --out result.json

Every trial gets another robot (mass, friction, supply voltage, command delay),
board (truck stiffness, rolling resistance), sensor error and starting pose.
"""

import argparse
import json
import math
import multiprocessing
from pathlib import Path

import numpy as np

from .rider import Rider
from .simulate import CONTROL_DT, SkateSimulation

FIRST_SEED = 500000
SECONDS = 10.
CARVE, CARVE_PERIOD = .4, 6.  # Swing the heading this far to each side, rad and s.
# Name: speed at the start (m/s), slope (degrees), heading swing (rad), feedback on.
RIDES = {
    "pushed, pose held stiff": (.6, 0., 0., False),
    "pushed, straight": (.6, 0., 0., True),
    "pushed, carving": (.6, 0., CARVE, True),
    "1 degree slope, pose held stiff": (.6, 1., 0., False),
    "1 degree slope, straight": (.6, 1., 0., True),
    "1 degree slope, carving": (.6, 1., CARVE, True),
}


def ride(simulation, seed, speed, slope, swing, feedback=True, seconds=SECONDS, on_step=None):
    """Return seconds up, metres ridden and the heading error, all from one trial."""
    rng = None if seed is None else np.random.default_rng(seed)
    simulation.reset(rng=rng, speed=speed, slope=math.radians(slope))
    noise = (lambda scale: 0.) if rng is None else (lambda scale: rng.normal(0., scale, 3))
    gravity_bias, gyro_bias = noise(.01), noise(.01)
    rider = Rider(simulation.home)
    steps, distance, errors = round(seconds / CONTROL_DT), 0., []
    for step in range(steps):
        heading = swing * math.sin(2 * math.pi * step * CONTROL_DT / CARVE_PERIOD)
        targets = rider.act(simulation.gravity() + gravity_bias + noise(.005),
                            simulation.gyro() + gyro_bias + noise(.02), heading)
        simulation.step(targets if feedback else simulation.home)
        if on_step:
            on_step(simulation, step)
        if not simulation.riding():
            return step * CONTROL_DT, distance, errors
        distance += abs(simulation.board_speed()) * CONTROL_DT
        errors.append(heading - simulation.board_pose()[2])
    return seconds, distance, errors


_simulation = None


def trial(job):
    global _simulation
    _simulation = _simulation or SkateSimulation()
    held, distance, errors = ride(_simulation, *job)
    return held, distance, float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args()
    result = dict(source="simulation", controller="feedback, not a trained policy", seconds=SECONDS,
                  trials=args.trials, seeds=[args.first_seed, args.first_seed + args.trials - 1], rides={})
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for name, settings in RIDES.items():
            jobs = [(args.first_seed + i, *settings) for i in range(args.trials)]
            held, distance, error = np.array(pool.map(trial, jobs, chunksize=2)).T
            result["rides"][name] = dict(
                up_all_the_time=int((held >= SECONDS).sum()), median_s=round(float(np.median(held)), 2),
                median_distance_m=round(float(np.median(distance)), 2),
                median_heading_error_deg=round(math.degrees(float(np.median(error))), 1))
            print(name, result["rides"][name], flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
