"""Test the complete reaction on random pick-ups and on everyday floor time.

    uv run python -m mjlab_microduck.wonderduck.picked_up.evaluate --output results.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import onnx

from .episodes import act, build, random_script, weight_share
from .reaction import SKILL, AngryDuck
from .simulate import CONTROL_DT
from .tantrum import build as build_tantrum, is_kick

DETECTOR = Path(__file__).with_name("detector.json")


def episode(job):
    seed, skill, lifted, detector, reacts = job
    script = random_script(seed, lifted=lifted)
    simulation = build(seed, script, skill)
    rng = np.random.default_rng([seed, 3])
    duck = AngryDuck(detector, seed=seed)
    off = back = mad = kicked = calm = None
    lowest = 1.
    false_alarms = floor_kicks = mad_steps = kick_steps = air_steps = 0
    for step in range(script.end):
        act(simulation, script, step, rng)
        simulation.step()
        share = weight_share(simulation)
        # The skill also contains the standing policy, so look at what the legs were told.
        kicking = simulation.skill == SKILL and is_kick(simulation.last_action)
        before = duck.mood
        commands = duck.update(simulation.telemetry())
        if reacts:
            simulation.request(commands)
        time = step * CONTROL_DT
        if off is None and step >= script.lift and share == 0.:
            off = time
        if back is None and step >= script.down and share > .3:
            back = time
        if duck.mood != "calm":
            false_alarms += before == "calm" and step < script.lift
            mad = time if mad is None and off is not None else mad
        if off is not None and step < script.down:
            air_steps += 1
            mad_steps += duck.mood != "calm"
            kick_steps += kicking
        if kicking and off is not None and kicked is None:
            kicked = time
        if back is not None:
            floor_kicks += kicking
        if step < script.lift or back is not None:
            lowest = min(lowest, simulation.upright())
        if back is not None:
            if duck.mood == "calm" and simulation.skill is None:
                calm = time if calm is None else calm
            else:
                calm = None
    since = lambda a, b: None if a is None or b is None else round(a - b, 3)
    return {"seed": seed, "lifted": lifted, "walking": script.walking, "grip": script.grip,
            "seconds": round(script.end * CONTROL_DT, 2), "false_alarms": int(false_alarms),
            "noticed_s": since(mad, off), "kicking_s": since(kicked, off), "calm_s": since(calm, back),
            "mad_share": round(mad_steps / air_steps, 3) if air_steps else None,
            "kicking_share": round(kick_steps / air_steps, 3) if air_steps else None,
            "floor_kick_s": round(floor_kicks * CONTROL_DT, 2), "fell": bool(lowest < .5),
            "on_its_feet": bool(simulation.upright() > .9)}


def summary(rows):
    held = [row for row in rows if row["lifted"]]
    floor = [row for row in rows if not row["lifted"]]

    def spread(key, group):
        values = [row[key] for row in group if row[key] is not None]
        return {"median": round(float(np.median(values)), 2), "p95": round(float(np.percentile(values, 95)), 2),
                "worst": round(float(max(values)), 2)} if values else None

    def pickups(group):
        return {"trials": len(group), "noticed": sum(row["noticed_s"] is not None for row in group),
                "calm_after_landing": sum(row["calm_s"] is not None for row in group),
                "never_fell": sum(not row["fell"] for row in group),
                "on_its_feet_at_the_end": sum(row["on_its_feet"] for row in group),
                "seconds_to_notice": spread("noticed_s", group), "seconds_to_first_kick": spread("kicking_s", group),
                "seconds_to_calm": spread("calm_s", group),
                "mad_share_of_air_time": round(float(np.mean([row["mad_share"] for row in group])), 3),
                "kicking_share_of_air_time": round(float(np.mean([row["kicking_share"] for row in group])), 3),
                "trials_that_kicked_less_than_a_third": sum(row["kicking_share"] < 1 / 3 for row in group)}

    result = {"source": "simulation", "seeds": [min(r["seed"] for r in rows), max(r["seed"] for r in rows)]}
    if held:
        result["pick_ups"] = pickups(held)
        for name, test in (("from_standing", lambda r: not r["walking"]), ("from_walking", lambda r: r["walking"]),
                           ("held_by_trunk", lambda r: r["grip"] == "trunk_base"),
                           ("held_by_head", lambda r: r["grip"] != "trunk_base")):
            result[name] = pickups([row for row in held if test(row)])
    if floor:
        result["never_lifted"] = {
            "trials": len(floor), "minutes": round(sum(row["seconds"] for row in floor) / 60., 1),
            "trials_with_a_false_alarm": sum(row["false_alarms"] > 0 for row in floor),
            "fell": sum(row["fell"] for row in floor)}
    result["false_alarms_before_pick_up"] = sum(row["false_alarms"] for row in held)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pick-ups", type=int, default=200)
    parser.add_argument("--floor", type=int, default=100, help="trials in which nobody lifts the robot")
    parser.add_argument("--seed", type=int, default=100_000, help="first seed; training uses 0 to 9999")
    parser.add_argument("--no-reaction", action="store_true", help="detect only, for comparison")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    detector = json.loads(DETECTOR.read_text())
    with tempfile.TemporaryDirectory() as folder:
        skill = str(Path(folder) / "tantrum.onnx")
        onnx.save(build_tantrum(), skill)
        jobs = [(args.seed + i, skill, i < args.pick_ups, detector, not args.no_reaction)
                for i in range(args.pick_ups + args.floor)]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(episode, jobs))
    result = summary(rows)
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**result, "trials": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
