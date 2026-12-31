"""Test the starts and endings that ordinary pick-ups never reach.

    uv run python -m mjlab_microduck.wonderduck.picked_up.safety --output safety.json

Each case replaces one part of the reaction with a fault or an unusual event:

mistaken             the detector wrongly says "lifted" for 0.6 to 2.5 s while
                     the robot stands or walks on the floor
stuck                the detector says "lifted" for the whole trial on the floor
long_hold            a real pick-up held for 11 to 15 s, past the point where
                     the tantrum gives way to sulking
program_dies         the reaction stops sending commands in mid-air
program_starts_late  the reaction starts while the robot is already held
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .episodes import act, build, random_script, weight_share
from .evaluate import DETECTOR
from .reaction import SKILLS, AngryDuck
from .simulate import CONTROL_DT
from .tantrum import export, is_kick

# Seed offsets, so that adding a case leaves the trials of the others unchanged.
CASES = {"mistaken": 6000, "stuck": 2000, "long_hold": 0, "program_dies": 3000, "program_starts_late": 4000}
ON_THE_FLOOR = ("mistaken", "stuck")


class WrongDetector:
    """Says "lifted" between two times, whatever the robot feels."""

    score = None

    def __init__(self, start, end):
        self.start, self.end, self.lifted = start, end, False

    def update(self, state):
        self.lifted = self.start <= state["t"] < self.end
        return self.lifted

    def reset(self):
        pass


def trial(job):
    case, seed, skill, detector = job
    script = random_script(seed, lifted=case not in ON_THE_FLOOR)
    if case == "long_hold":
        held = int(np.random.default_rng([seed, 9]).integers(550, 750))
        longer = held - (script.down - script.lift)
        script = dataclasses.replace(script, down=script.down + longer, release=script.release + longer,
                                     end=script.end + longer)
    simulation = build(seed, script, skill)
    rng = np.random.default_rng([seed, 3])
    duck = AngryDuck(detector, seed=seed)
    dies = script.lift + int(rng.integers(60, script.down - script.lift)) if case == "program_dies" else 10**9
    starts = script.lift + int(rng.integers(40, 100)) if case == "program_starts_late" else 0
    alarm = int(rng.integers(60, 300))
    end = script.end
    if case == "mistaken":
        duck.detector = WrongDetector(alarm * CONTROL_DT, alarm * CONTROL_DT + float(rng.uniform(.6, 2.5)))
        end = alarm + 330
    elif case == "stuck":
        duck.detector = WrongDetector(0., float("inf"))
        end = 700
    back = calm = None
    lowest, floor_kicks, sulked = 1., 0, False
    for step in range(end):
        act(simulation, script, step, rng)
        simulation.step()
        share = weight_share(simulation)
        if starts <= step < dies:
            simulation.request(duck.update(simulation.telemetry()))
        sulked |= duck.mood == "sulking"
        if back is None and step >= script.down and share > .3:
            back = step
        if step < script.lift or back is not None:
            lowest = min(lowest, simulation.upright())
            floor_kicks += simulation.skill in SKILLS and is_kick(simulation.last_action)
        if back is not None:
            quiet = simulation.skill is None and (duck.mood == "calm" or step >= dies)
            calm = (step if calm is None else calm) if quiet else None
    return {"case": case, "seed": seed, "walking": script.walking, "fell": bool(lowest < .5),
            "on_its_feet": bool(simulation.upright() > .9), "sulked": bool(sulked),
            "floor_kick_s": round(floor_kicks * CONTROL_DT, 2),
            "calm_s": None if calm is None or back is None else round((calm - back) * CONTROL_DT, 2)}


def summary(rows):
    result = {"source": "simulation"}
    for case in CASES:
        group = [row for row in rows if row["case"] == case]
        if not group:
            continue
        walking = [row for row in group if row["walking"]]
        calm = [row["calm_s"] for row in group if row["calm_s"] is not None]
        result[case] = {
            "trials": len(group), "seeds": [group[0]["seed"], group[-1]["seed"]],
            "fell": sum(row["fell"] for row in group), "walking_trials": len(walking),
            "fell_while_walking": sum(row["fell"] for row in walking),
            "on_its_feet_at_the_end": sum(row["on_its_feet"] for row in group),
            "mean_seconds_of_kicks_on_the_floor": round(float(np.mean([row["floor_kick_s"] for row in group])), 2)}
        if case == "long_hold":
            result[case]["sulked"] = sum(row["sulked"] for row in group)
        if case not in ON_THE_FLOOR:
            result[case]["calm_after_landing"] = len(calm)
            result[case]["worst_seconds_to_calm"] = max(calm) if calm else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=100, help="for each case")
    parser.add_argument("--seed", type=int, default=800_000)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    detector = json.loads(DETECTOR.read_text())
    with tempfile.TemporaryDirectory() as folder:
        skill = str(export(folder))
        jobs = [(case, args.seed + CASES[case] + i, skill, detector) for case in args.cases for i in range(args.trials)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(trial, jobs))
    result = summary(rows)
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**result, "trials": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
