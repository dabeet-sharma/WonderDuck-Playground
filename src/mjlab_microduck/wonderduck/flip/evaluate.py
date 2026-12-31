"""Test the front flip on random robots, one at a time.

    uv run python -m mjlab_microduck.wonderduck.flip.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in.
Each trial has its own battery voltage, motor delay, floor grip, weight and
starting tilt. As on the robot, Hiwonder's standing policy holds the duck, the flip
policy takes over for one second, and the standing policy takes it back. A
trial counts as landed if the trunk went round exactly once and the duck stands
still and upright at the end. It is a clean landing if nothing but its feet touched
the floor from the touchdown on.

Two more tests end the skill 0.1 s early and 0.1 s late, in case the robot's timing
is off, and one looks whether the duck still stands after 10 s instead of 4. Each trial also reports whether the robot's limp reflex would trip once
the standing policy is back; the robot switches that reflex off during a skill.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from ..infer_velocity import CONTROL_DT, PHYSICS_DT, VelocitySimulation, load_session, parse_args
from ..running.evaluate import LimpFall
from ..running.fastsim import lighten
from ..running.task import world_down
from .task import SKILL, STANDING, TOUCH, TURN, pitch_of

POLICY = Path(__file__).resolve().parents[4] / "policies/front-flip/policy.onnx"
FIRST_SEED = 800000
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
START = 1.  # When the flip begins, seconds.
TESTS = ("flip", "weak battery", "slippery floor", "cut short", "runs long", "long hold")
TIMING = {"cut short": -5, "runs long": 5}  # Steps that the robot ends the skill early or late.


@lru_cache(maxsize=2)
def load(policy, change=None):
    """The simulator with a policy in it. ``change`` can edit the robot model."""
    args = parse_args(["velocity", str(policy), "--velocity-limits", "3", "1", "2"], replay=True)
    args.customize_scene = lambda spec: [step(spec) for step in (lighten, change) if step]
    simulation = VelocitySimulation(args)
    model = simulation.model
    simulation.flipping, simulation.standing = simulation.session, load_session(STANDING)
    simulation.nominal = model.body_mass.copy(), model.body_inertia.copy(), model.body_ipos.copy()
    simulation.feet = [model.geom(f"{side}_foot_collision").id for side in ("left", "right")]
    return simulation


def floor_forces(simulation):
    """The floor's push on the feet and on everything else, and the bodies it pushes, in newtons."""
    model, data = simulation.model, simulation.data
    feet, rest, parts, force = 0., 0., set(), np.zeros(6)
    for index in range(data.ncon):
        pair = data.contact.geom[index]
        bodies = model.geom_bodyid[pair]
        if bodies.all() or data.contact.efc_address[index] < 0:
            continue
        mujoco.mj_contactForce(model, data, index, force)
        if force[0] < TOUCH:
            continue
        if any(geom in simulation.feet for geom in pair):
            feet += force[0]
        else:
            rest += force[0]
            parts.add(model.body(int(bodies.max())).name)
    return feet, rest, parts


def forward_turn(down, before):
    """The trunk's turn since it was tipped forward by ``before``, and how far it is tipped now."""
    tilt = pitch_of(down)[0]
    return (tilt - before + math.pi) % TURN - math.pi, tilt


def randomize(simulation, test, rng, body_grip=None):
    """Start again with another random robot, tilted a little."""
    model, data, root, trunk = simulation.model, simulation.data, simulation.root_qpos, simulation.trunk
    model.body_mass[:], model.body_inertia[:], model.body_ipos[:] = simulation.nominal
    volts, grip, weight = rng.uniform(7., 8.2), rng.uniform(.6, 1.3), rng.uniform(.95, 1.05)
    volts = 6.6 if test == "weak battery" else volts
    grip = .4 if test == "slippery floor" else grip
    simulation.motor.model.actuator.vin = volts
    limit = volts * simulation.motor.model.kt.value / simulation.motor.model.R.value
    model.actuator_forcerange[:] = -limit, limit
    for foot in simulation.feet:
        model.geom_friction[foot, 0] = grip
    if body_grip is not None:
        parts = [g for g in np.flatnonzero(model.geom_priority == 1) if g not in simulation.feet]
        model.geom_friction[parts, 0] = body_grip
    model.body_mass[trunk] *= weight
    model.body_inertia[trunk] *= weight
    model.body_ipos[trunk] += rng.uniform(-.005, .005, 3)
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    model.dof_frictionloss[joints] = 0.  # Left over from the previous robot; updated every step.
    mujoco.mj_setConst(model, data)
    simulation.adapter.lag = int(rng.integers(3, 7))
    simulation.reset()
    roll, pitch = np.radians(rng.uniform(-2, 2, 2))
    data.qpos[root + 3:root + 7] = [1, roll / 2, pitch / 2, 0]
    data.qpos[root + 3:root + 7] /= np.linalg.norm(data.qpos[root + 3:root + 7])


def run(policy, test, seed, *, seconds=4., start=START, record=None, skill=SKILL, turning=forward_turn,
        body_grip=None, limp_for=0., reflex=None):
    """One attempt. Returns what happened.

    ``skill`` is how many steps the policy is in charge, and ``turning`` measures the turn.
    ``body_grip`` is the friction of everything but the feet, 1 if left out. With
    ``limp_for``, the motors go slack for that many seconds each time the limp reflex trips.
    ``reflex`` is the limp reflex to watch with; left out, one that is always ready.
    """
    rng = np.random.default_rng(seed)
    simulation = load(policy)
    randomize(simulation, test, rng, body_grip)
    model, data, root, trunk = simulation.model, simulation.data, simulation.root_qpos, simulation.trunk
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    begin = round((start + rng.uniform(-.3, .3)) / CONTROL_DT)
    skill += TIMING.get(test, 0)
    seconds = 10. if test == "long hold" else seconds
    before, turned, furthest, flown = turning(world_down(data.qpos[None, root + 3:root + 7]), 0.)[1], 0., 0., 0.
    stretch, longest = 0., 0.
    rest_time, rest_peak, foot_peak, parts, late_parts = 0., 0., 0., set(), set()
    landed_at, power = None, []
    reflex, limp = reflex or LimpFall(), None  # The robot switches this reflex off while a skill runs.
    slack_until, times_limp = 0, 0
    for step in range(round(seconds / CONTROL_DT)):
        flipping = begin <= step < begin + skill
        simulation.session = simulation.flipping if flipping else simulation.standing
        simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
        simulation.control_step()
        for _ in range(SUBSTEPS):
            if step < slack_until:
                data.ctrl[:] = 0.
                mujoco.mj_step(model, data)
            else:
                simulation.physics_step()
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
            feet, rest, touching = floor_forces(simulation)
            change, before = turning(world_down(data.qpos[None, root + 3:root + 7]), before)
            turned += change
            foot_peak, rest_peak = max(foot_peak, feet), max(rest_peak, rest)
            rest_time += PHYSICS_DT * (rest > 0)
            if feet == rest == 0.:
                stretch += PHYSICS_DT
                flown += max(turned - furthest, 0.)
                longest = max(longest, stretch)
            else:
                stretch = 0.
            furthest = max(furthest, turned)
            if landed_at is None and turned > TURN - .8 and feet > 0:
                landed_at = data.time
            (parts if landed_at is None else late_parts).update(touching)
        if step < max(begin + skill, slack_until):
            reflex.reset()
        elif (limp is None or limp_for) and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2],
                                                         simulation.adapter.body_gyro()):
            limp = limp if limp is not None else round((step + 1 - begin - skill) * CONTROL_DT, 2)
            times_limp += 1
            slack_until = step + 1 + round(limp_for / CONTROL_DT)
        if record is not None:
            record.append(data.qpos.copy())
    upright = data.xmat[trunk][8]
    moving = float(np.linalg.norm(data.qvel[:6]))
    standing = bool(upright > .95 and moving < .5 and data.qpos[root + 2] > .09)
    round_once = TURN - .3 < turned < TURN + .3
    return dict(
        seed=seed, landed=bool(round_once and standing), clean=bool(round_once and standing and not late_parts),
        standing=standing, limp_reflex_s=limp, times_limp=times_limp,
        turned_deg=round(math.degrees(turned)), turned_in_air_deg=round(math.degrees(flown)),
        longest_airtime_s=round(longest, 3), floor_time_s=round(float(rest_time), 3), parts_on_floor=sorted(parts),
        parts_on_floor_after_landing=sorted(late_parts), body_force_n=round(float(rest_peak), 1),
        foot_force_n=round(float(foot_peak), 1),
        seconds_to_land=None if landed_at is None else round(landed_at - begin * CONTROL_DT, 2),
        moved_m=round(float(np.hypot(*data.qpos[root:root + 2])), 3), peak_watts=round(float(np.max(power)), 1))


def summarize(trials):
    summary = dict(trials=len(trials), landed=sum(t["landed"] for t in trials),
                   clean=sum(t["clean"] for t in trials),
                   standing=sum(t["standing"] for t in trials),
                   reflex_never_tripped=sum(t.get("limp_reflex_s") is None for t in trials),
                   body_never_touched_the_floor=sum(not t["floor_time_s"] for t in trials))
    for name in ("turned_deg", "turned_in_air_deg", "longest_airtime_s", "floor_time_s", "body_force_n",
                 "foot_force_n", "seconds_to_land", "moved_m", "peak_watts"):
        values = [t[name] for t in trials if t[name] is not None]
        if values:
            summary[name] = round(float(np.median(values)), 3)
    return summary


def _job(job):
    return run(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    load(args.policy)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:15s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, first_seed=args.seed, simulation=True,
                                            results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
