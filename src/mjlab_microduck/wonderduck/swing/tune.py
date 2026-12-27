"""Search for the pumping movement in simulation. No GPU needed.

    uv run --with cma python -m mjlab_microduck.wonderduck.swing.tune
"""

import argparse
import json

import numpy as np

from .evaluate import run, workers
from .pump import PARAMETERS, POSE_LIMITS, PUMP_JOINTS, Pump
from .model import CORD_LENGTH, SEATED

SPAN = np.ptp(POSE_LIMITS, axis=1)
SEATED_ROW = np.array([SEATED[name] for name in PUMP_JOINTS])
STEADY_SCALE = np.array([0.2, 0.2, 1.0])  # Rates run much larger than turned angles.
# Tuning seeds stay below 100000; evaluation uses higher ones.


def to_vector(parameters):
    movement = np.array(parameters["movement"], dtype=float)
    movement[:, 0] -= SEATED_ROW
    return np.r_[(movement / SPAN[:, None]).ravel(), (np.array(parameters["steady"]) / STEADY_SCALE).ravel()]


def to_parameters(vector):
    movement = np.reshape(vector[:25], (5, 5)) * SPAN[:, None]
    movement[:, 0] += SEATED_ROW
    return dict(movement=movement.round(4).tolist(),
                steady=(np.reshape(vector[25:], (5, 3)) * STEADY_SCALE).round(4).tolist())


def score(job):
    """Swing angle late in the run, minus the cost of bad behaviour."""
    vector, seed, seconds, start = job
    parameters = to_parameters(vector)
    result = run(Pump(parameters), seed, seconds, start_angle=np.radians(start))
    value = min(result["late_angle_deg"], 80.0)
    value -= 200 * result["contact_share"] + 1.0 * max(result["twist_deg"] - 5, 0)
    value -= 500 * max(result["sideways_m"] - 0.01, 0) + 0.5 * max(result["lean_deg"] - 20, 0)
    value -= 1000 * max(CORD_LENGTH - 0.008 - result["shortest_cord_m"], 0)
    movement = np.array(parameters["movement"])
    reach = np.abs(movement[:, 1:]).sum(1) + np.abs(movement[:, 0] - POSE_LIMITS.mean(1)) - SPAN / 2
    return value - 2 * np.maximum(reach / SPAN, 0).sum()


def main():
    import cma

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=14.0)
    parser.add_argument("--starts", type=float, nargs="+", default=[0, 0, 20, 45],
                        help="starting angles in degrees; each gets its own random robot")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--spread", type=float, default=0.1, help="how far to search at first")
    args = parser.parse_args()
    base = to_vector(json.loads(PARAMETERS.read_text()))
    starts = args.starts
    search = cma.CMAEvolutionStrategy(base, args.spread, dict(seed=1, popsize=16, verbose=-9))
    with workers() as pool:
        for generation in range(args.generations):
            candidates = search.ask()
            first = args.first_seed + generation * len(starts)
            jobs = [(x, first + i, args.seconds, angle) for x in candidates
                    for i, angle in enumerate(starts)]
            values = np.reshape(pool.map(score, jobs, chunksize=2), (-1, len(starts))).mean(1)
            search.tell(candidates, -values)
            if generation % 5 == 4 or generation == args.generations - 1:
                PARAMETERS.write_text(json.dumps(to_parameters(search.mean), indent=1) + "\n")
                print(f"generation {generation + 1}: best {values.max():.1f}, mean {values.mean():.1f}", flush=True)


if __name__ == "__main__":
    main()
