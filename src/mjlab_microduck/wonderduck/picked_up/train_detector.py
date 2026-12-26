"""Fit the lift detector on simulated pick-ups. Runs on a CPU in a few minutes.

    uv run python -m mjlab_microduck.wonderduck.picked_up.train_detector
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import onnx

from .episodes import act, build, random_script, weight_share
from .reaction import SKILL, SKILL_SECONDS, LiftDetector
from .simulate import CHAIN_WINDOW
from .tantrum import build as build_tantrum

MODES = ("stand", "walk", SKILL)
# Window length in 20 ms steps, steps of full agreement needed to change the
# evidence by one, and the evidence at which the verdict flips. Kicking on the
# floor is the costly mistake, so it takes little to stop a tantrum.
DECISION = {"stand": (15, 8, .95, -.3), "walk": (15, 12, .95, -.3), SKILL: (12, 5, .95, 0.)}


def record(job):
    seed, skill = job
    script = random_script(seed, lifted=seed % 4 != 0)
    simulation = build(seed, script, skill)
    rng = np.random.default_rng([seed, 3])
    # The tantrum is forced on at a random time, also long after landing, so the
    # model sees kicking legs both in the air and on the floor.
    kick = (script.lift if seed % 4 else 100) + int(rng.integers(15, 100)) if rng.random() < .6 else 10**9
    stop = script.release + int(rng.integers(-10, 20)) if seed % 4 else kick + 40
    features, lifted, modes, shares, last = [], [], [], [], None
    for step in range(min(script.end, 700)):
        act(simulation, script, step, rng)
        if step == kick:
            simulation.skill, simulation.skill_left = SKILL, SKILL_SECONDS
        if kick <= step < stop:
            simulation.skill_asked = CHAIN_WINDOW  # keep it repeating, as the reaction does
        if step == stop:
            simulation.skill = None
        simulation.step()
        state = simulation.telemetry()
        if state["policy"] != last:
            last = state["policy"]
            window = DECISION[last][0]
            probe = LiftDetector({"modes": {}})
            probe.rows = deque(maxlen=window)
            shares.clear()
        probe.rows.append(probe.row(state))
        shares.append(weight_share(simulation))
        recent = shares[-window:]
        if len(recent) < window or state["safety"]["fallen"]:
            continue
        # Skip the moments when hand and floor share the weight.
        if max(recent) == 0. or np.mean(recent) > .7:
            features.append(probe.features())
            lifted.append(max(recent) == 0.)
            modes.append(MODES.index(last))
    return np.array(features, np.float32), np.array(lifted), np.array(modes), np.full(len(modes), seed)


def fit(x, y, ridge=2e-3, steps=40):
    """Logistic regression by Newton's method, with both classes weighted equally."""
    a = np.c_[x, np.ones(len(x))]
    w = np.zeros(a.shape[1])
    balance = np.where(y, .5 / y.mean(), .5 / (1. - y.mean())) / len(y)
    penalty = np.full(a.shape[1], ridge)
    penalty[-1] = 0.
    for _ in range(steps):
        p = 1. / (1. + np.exp(-np.clip(a @ w, -30., 30.)))
        gradient = a.T @ (balance * (p - y)) + penalty * w
        hessian = (a * (balance * p * (1. - p))[:, None]).T @ a + np.diag(penalty + 1e-9)
        change = np.linalg.solve(hessian, gradient)
        w -= change
        if np.abs(change).max() < 1e-6:
            break
    return w[:-1], w[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("detector.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        skill = str(Path(folder) / "tantrum.onnx")
        onnx.save(build_tantrum(), skill)
        with ProcessPoolExecutor(args.workers) as pool:
            parts = list(pool.map(record, [(seed, skill) for seed in range(args.episodes)], chunksize=4))
    x, y, mode, seed = (np.concatenate([part[i] for part in parts if len(part[2])]) for i in range(4))
    held_out = seed % 5 == 4
    result = {"episodes": args.episodes, "modes": {}}
    for index, name in enumerate(MODES):
        rows = mode == index
        mean, scale = x[rows].mean(0), x[rows].std(0) + 1e-3
        z = (x - mean) / scale
        weights, bias = fit(z[rows & ~held_out], y[rows & ~held_out])
        guess = z[rows & held_out] @ weights + bias > 0
        truth = y[rows & held_out]
        print(f"{name:8} {rows.sum():6d} windows; held-out windows wrong: "
              f"on the floor {100 * guess[~truth].mean():.2f}%, in the air {100 * (~guess[truth]).mean():.2f}%")
        window, ticks, up, down = DECISION[name]
        result["modes"][name] = {
            "window": window, "ticks": ticks, "up": up, "down": down, "bias": round(float(bias), 5),
            **{key: [round(float(v), 5) for v in values]
               for key, values in (("weights", weights), ("mean", mean), ("scale", scale))}}
    args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
