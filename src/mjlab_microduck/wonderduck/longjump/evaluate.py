"""Test the long jump on random robots, one at a time, over a real gap.

    uv run python -m mjlab_microduck.wonderduck.longjump.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in. The
floor is two platforms with a trench between them, so a duck that jumps short falls
in. The running policy runs, hands over to the jump policy near the trench for 1.4 seconds
and takes back. Each trial has its own battery voltage, motor delay, floor grip, weight, starting
tilt and length of run-up. The duck is told where the gap is, up to 1.5 cm wrong. A
trial counts as cleared if the duck stands upright on the far side at the end and
never reached down into the trench.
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

from ..flip.task import STANDING
from ..infer_velocity import CONTROL_DT, PHYSICS_DT, VelocitySimulation, load_session, parse_args
from ..running.evaluate import POLICY as RUNNING, LimpFall
from ..running.fastsim import lighten
from .task import DISTANCE, SKILL, SPEED, STOP, TAKEOVER, WIDTH, gap_inputs, steering, step_inputs

POLICY = Path(__file__).resolve().parents[4] / "policies/long-jump/policy.onnx"
FIRST_SEED = 900000
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
RUN_UP, DEPTH = 1.5, .08  # Metres.
MARGIN = .03  # The policy leaps late, so it is told that the gap is this much nearer.
SINK, INSIDE = .01, .002  # A touch this deep, or this far from the edges, is in the trench. Feet sink in up to 6 mm.
LEAD = round(1. / CONTROL_DT)  # Policy steps that the standing policy holds the duck before the run.
TESTS = ("normal", "weak battery", "slippery floor")


def dig(spec, width, depth=DEPTH):
    """Replace the floor by two platforms with a trench between them, and return the platforms."""
    ground = spec.geom("ground")
    ground.pos = [0, 0, -depth]
    platforms = []
    for name, start, end in (("near", -2., RUN_UP), ("far", RUN_UP + width, RUN_UP + width + 6.)):
        platforms.append(spec.worldbody.add_geom(
            name=f"{name}_side", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[(start + end) / 2, 0, -depth / 2],
            size=[(end - start) / 2, 1.5, depth / 2], friction=ground.friction))
    return platforms


@lru_cache(maxsize=8)
def load(policy, width):
    def customize(spec):
        lighten(spec)
        dig(spec, width)

    args = parse_args(["velocity", str(policy), "--velocity-limits", "3", "1", "2"], replay=True)
    args.customize_scene = customize
    simulation = VelocitySimulation(args)
    simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
    model = simulation.model
    simulation.jumping, simulation.running = simulation.session, load_session(RUNNING)
    simulation.standing = load_session(STANDING)
    simulation.nominal = model.body_mass.copy(), model.body_inertia.copy(), model.body_ipos.copy()
    simulation.feet = [model.geom(f"{side}_foot_collision").id for side in ("left", "right")]
    return simulation


def run(policy, test, seed, width, *, seconds=None, margin=MARGIN, record=None, whole=True, error=None):
    """One attempt at a gap of ``width`` metres. Returns what happened.

    With ``whole``, Hiwonder's standing policy holds the duck for a second before the run and
    takes it back once the running policy has stopped it, as on the robot; the duck then has to
    stand still at the end. ``error`` is how far off the duck is told the gap is, in metres,
    instead of a random error of up to 1.5 cm.

    ``margin`` is how much nearer the policy is told the gap is, so that it does not leap from the very edge.
    """
    rng = np.random.default_rng(seed)
    simulation = load(policy, width)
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
    model.body_mass[trunk] *= weight
    model.body_inertia[trunk] *= weight
    model.body_ipos[trunk] += rng.uniform(-.005, .005, 3)
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    model.dof_frictionloss[joints] = 0.  # Left over from the previous robot; updated every step.
    mujoco.mj_setConst(model, data)
    simulation.adapter.lag = int(rng.integers(3, 7))
    simulation.reset()
    roll, pitch = np.radians(rng.uniform(-2, 2, 2))
    data.qpos[root] = rng.uniform(-.2, .2)
    data.qpos[root + 3:root + 7] = [1, roll / 2, pitch / 2, 0]
    data.qpos[root + 3:root + 7] /= np.linalg.norm(data.qpos[root + 3:root + 7])
    misjudged = rng.uniform(-.015, .015)
    misjudged = misjudged if error is None else error
    lead = LEAD if whole else 0
    seconds = seconds or (8. if whole else 5.)
    takeoff, landing, crossed, trench, peak = -math.inf, math.inf, None, False, 0.
    begin = math.inf
    speed, flight, longest, reflex, limp, fell = 0., 0., 0., LimpFall(), None, False
    force = np.zeros(6)
    for step in range(round(seconds / CONTROL_DT)):
        x, y, z = data.qpos[root:root + 3]
        distance = RUN_UP - x
        ahead = distance + width > -.3
        seen = distance - margin + misjudged + rng.uniform(-.005, .005)
        if seen + width / 2 < TAKEOVER:
            begin = min(begin, step)
        simulation.session = simulation.jumping if begin <= step < begin + SKILL else simulation.running
        held = step < lead or (whole and crossed is not None and step >= crossed + STOP)
        if held:
            simulation.session = simulation.standing
        simulation.body_command[[DISTANCE - 55, WIDTH - 55]] = (
            gap_inputs(seen, width) if ahead else gap_inputs(math.inf, 0.))
        if held:  # The standing policy reads these as commands for the body.
            simulation.body_command[[DISTANCE - 55, WIDTH - 55]] = 0.
        # The adapter shuffles these four into the policy's order.
        simulation.head_offset[simulation.adapter._head_command_indices[:2]] = (
            (0., 0.) if held else step_inputs(seen + width / 2))
        if crossed is None and distance + width < -.5:
            crossed = step
        going = crossed is None and step >= lead
        rotation = data.xmat[trunk].reshape(3, 3)
        heading = math.atan2(rotation[1, 0], rotation[0, 0])
        simulation.set_velocity((SPEED * going, 0., float(steering(heading, y)) * going))
        simulation.control_step()
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            touching = False
            for index in range(data.ncon):
                contact = data.contact[index]
                if model.geom_bodyid[contact.geom].all() or contact.efc_address < 0:
                    continue
                mujoco.mj_contactForce(model, data, index, force)
                if force[0] <= 0:
                    continue
                touching = True
                inside = min(contact.pos[0] - RUN_UP, RUN_UP + width - contact.pos[0])
                trench |= bool(-contact.pos[2] > SINK or inside > INSIDE)
                peak = max(peak, force[0])
                if contact.pos[0] < RUN_UP + width / 2:
                    takeoff = max(takeoff, contact.pos[0])
                else:
                    landing = min(landing, contact.pos[0])
            over = RUN_UP - .15 < data.qpos[root] < RUN_UP + width + .15
            flight = 0. if touching else flight + PHYSICS_DT
            if over:
                longest = max(longest, flight)
            if RUN_UP - .1 < data.qpos[root] < RUN_UP + width:
                speed = max(speed, float(data.qvel[simulation.root_dof]))
        if limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round((step + 1) * CONTROL_DT, 2)
        if record is not None:
            record.append(data.qpos.copy())
        if data.xmat[trunk][8] < .5 or data.qpos[root + 2] < .05:
            fell = True
            break
    standing = not fell and bool(data.xmat[trunk][8] > .9)
    if whole:  # Also at rest, as after the other tricks.
        standing &= bool(data.xmat[trunk][8] > .95 and np.linalg.norm(data.qvel[:6]) < .5 and data.qpos[root + 2] > .09)
    return dict(
        seed=seed, standing=standing, cleared=bool(standing and crossed is not None and not trench), fell=fell,
        reached_far_side=crossed is not None, touched_trench=trench,
        jump_m=round(float(landing - takeoff), 3) if math.isfinite(landing - takeoff) else None,
        spare_before_m=round(float(RUN_UP - takeoff), 3) if math.isfinite(takeoff) else None,
        spare_after_m=round(float(landing - RUN_UP - width), 3) if math.isfinite(landing) else None,
        airtime_s=round(longest, 3), speed=round(speed, 2), foot_force_n=round(float(peak), 1), limp_reflex_s=limp)


def summarize(trials):
    good = [trial for trial in trials if trial["cleared"]]
    summary = dict(trials=len(trials), cleared=len(good), fell=sum(t["fell"] for t in trials),
                   touched_trench=sum(t["touched_trench"] for t in trials),
                   reflex_never_tripped=sum(t["limp_reflex_s"] is None for t in trials))
    for name in ("jump_m", "airtime_s", "speed", "foot_force_n"):
        if good:
            summary[name] = round(float(np.median([t[name] for t in good])), 3)
    return summary


def _job(job):
    *job, options = job
    return run(*job, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--running", action="store_true", help="test the running policy instead, which can't see gaps")
    parser.add_argument("--widths", type=float, nargs="+", default=[.14], help="gaps to test, metres")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bare", action="store_true", help="leave out the standing policy before and after")
    parser.add_argument("--error", type=float, help="tell the duck the gap is this many metres further than it is")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    policy = RUNNING if args.running else args.policy
    report, options = {}, dict(whole=not args.bare, error=args.error)
    for width in args.widths:
        load(policy, width)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for width in args.widths:
            for test in args.tests:
                trials = list(pool.map(_job, [(policy, test, args.seed + i, width, options) for i in range(args.trials)]))
                report[f"{test}, {width * 100:g} cm"] = dict(summary=summarize(trials), trials=trials)
                print(f"{test:15s}{width * 100:5.1f} cm", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            policy="the running policy" if args.running else policy.name, first_seed=args.seed, simulation=True,
            results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
