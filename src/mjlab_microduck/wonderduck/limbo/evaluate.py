"""Send random ducks under a solid bar, one at a time.

    uv run python -m mjlab_microduck.wonderduck.limbo.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in. Each
trial has its own battery voltage, motor delay, floor grip, weight and starting tilt.
The bar is solid and every part of the duck can hit it.

Each trial is the whole routine: Hiwonder's standing policy holds the duck for a second,
the limbo policy walks it to the bar, folds it up, takes it under, unfolds it and stops,
and the standing policy takes it back. It passes if nothing ever touched the bar, the
duck went under its middle part, where posts 20 cm to each side would leave it room, and
it ends standing still and upright behind the bar. ``--walking`` sends Hiwonder's walking
policy under instead, with its head told to go down as far as it will.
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
from ..infer_velocity import CONTROL_DT, VelocitySimulation, load_session, parse_args
from ..running.evaluate import SUBSTEPS, LimpFall
from ..running.fastsim import WALKING
from ..running.task import yaw_of
from .task import LOW, RATE, TALL, TOP_SPEED, low_input

POLICY = Path(__file__).resolve().parents[4] / "policies/limbo/policy.onnx"
FIRST_SEED = 1000000
HEIGHTS = (.20, .16, .14, .135, .13)
TESTS = ("normal", "shoved", "weak battery", "slippery floor", "wrong distance")
BAR_RADIUS = .004
HOLD, SETTLE, REST = 1., 1.5, 2.5  # Seconds standing first, stopping behind the bar, and standing at the end.
START = .7  # The bar is this far ahead of the trunk, metres,
BEHIND = .35  # and the duck stops this far past it.
AHEAD, PAST = .20, .16  # It is folded up while the bar is between these distances ahead of and behind the trunk.
MARGIN = .004  # It is told that the bar hangs this much lower than it does.
MISJUDGED = .02  # Largest error in the distance to the bar that it is told, metres.
ROOM = .10  # The trunk may be this far to the side at the bar, which leaves 2 cm to posts 20 cm out.
WRONG = .05  # The error in the "wrong distance" test.
HEAD_DOWN = -1.9, .9  # Neck and head command for the walking policy: the lowest of the ones tried.


def allowed_height(before, distance, bar):
    """The next height to ask for, with the bar ``distance`` metres ahead of the trunk."""
    drop = TALL - bar
    down_from = AHEAD + drop / RATE * TOP_SPEED  # Folding up takes a moment.
    goal = bar if -PAST < distance < down_from else TALL
    return before + float(np.clip(goal - before, -RATE * CONTROL_DT, RATE * CONTROL_DT))


def add_bar(spec):
    """A bar across the path that every part of the duck can hit."""
    bar = spec.worldbody.add_body(name="limbo_bar", pos=[START, 0., 1.])
    parts = [geom for geom in spec.geoms if geom.parent.name != "world"]
    bar.add_geom(name="limbo_bar", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, -.25, 0, 0, .25, 0],
                 size=[BAR_RADIUS, 0, 0], contype=0, conaffinity=0, rgba=[1, .35, .1, 1])
    for index, geom in enumerate(parts):
        geom.name = geom.name or f"unnamed_{index}"
        geom.group = 1 if geom.group == 2 else geom.group  # So that the covers stay in the model.
        spec.add_pair(name=f"limbo_{index}", geomname1="limbo_bar", geomname2=geom.name)


@lru_cache(maxsize=4)
def load(policy):
    args = parse_args(["velocity", str(policy), "--collision-profile", "full"], replay=True)
    args.customize_scene = add_bar
    simulation = VelocitySimulation(args)
    simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
    simulation.own, simulation.standing = simulation.session, load_session(STANDING)
    model = simulation.model
    simulation.nominal = model.body_mass.copy(), model.body_inertia.copy(), model.body_ipos.copy()
    simulation.feet = [model.geom(f"{side}_foot_collision").id for side in ("left", "right")]
    simulation.bar_body, simulation.bar = model.body("limbo_bar").id, model.geom("limbo_bar").id
    return simulation


def highest(model, data, skip):
    """Height of the highest point of the duck, and the part it belongs to."""
    top, part = -1., None
    for geom in range(model.ngeom):
        if geom == skip or not model.geom_bodyid[geom] or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        z = data.geom_xpos[geom, 2]
        if z + model.geom_rbound[geom] <= top:
            continue
        mesh = model.geom_dataid[geom]
        points = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
        reach = z + float((points @ data.geom_xmat[geom, 6:]).max())
        if reach > top:
            top, part = reach, model.geom(geom).name
    return top, part


def run(policy, test, seed, height, *, margin=MARGIN, speed=TOP_SPEED, record=None):
    """Send one duck under a bar whose lower edge is ``height`` metres up, and return what happened."""
    rng = np.random.default_rng(seed)
    walking = Path(policy) == WALKING
    simulation = load(policy)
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
    model.body_pos[simulation.bar_body] = START, 0., height + BAR_RADIUS
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    model.dof_frictionloss[joints] = 0.  # Left over from the previous robot; updated every step.
    mujoco.mj_setConst(model, data)
    simulation.adapter.lag = int(rng.integers(3, 7))
    simulation.reset()
    roll, pitch = np.radians(rng.uniform(-2, 2, 2))
    data.qpos[root + 3:root + 7] = [1, roll / 2, pitch / 2, 0]
    data.qpos[root + 3:root + 7] /= np.linalg.norm(data.qpos[root + 3:root + 7])
    misjudged = rng.uniform(-MISJUDGED, MISJUDGED)
    if test == "wrong distance":
        misjudged = rng.choice([-1., 1.]) * WRONG
    shoves = {round(t / CONTROL_DT): rng.uniform(0, math.tau) for t in (2., 3.5, 5.)}
    allowed, stopped, fell, touched, part, power, tops = TALL, None, False, None, None, [], []
    reflex, limp, path, aside = LimpFall(), None, [], 0.
    for step in range(round(16 / CONTROL_DT)):
        now = step * CONTROL_DT
        x, y = data.qpos[root:root + 2]
        yaw = float(yaw_of(data.qpos[None, root + 3:root + 7])[0])
        distance = START - x
        if stopped is None and distance < -BEHIND:
            stopped = now
        if stopped is not None and now > stopped + SETTLE + REST:
            break
        mine = now >= HOLD and (stopped is None or now < stopped + SETTLE)
        going = mine and stopped is None
        simulation.session = simulation.own if mine else simulation.standing
        if mine:
            allowed = allowed_height(allowed, distance + misjudged, height - margin)
        simulation.body_command[:] = 0.
        simulation.head_offset[:] = 0.
        if walking and mine:
            simulation.head_offset[simulation.adapter._head_command_indices[:2]] = (
                np.array(HEAD_DOWN) * min(1., (TALL - allowed) / .01))
        elif mine:
            simulation.body_command[LOW - 55] = low_input(allowed)
        turn = float(np.clip(2. * (-math.atan(y / .3) - yaw), -.6, .6)) * going
        simulation.set_velocity((speed * going, 0., turn))
        simulation.control_step()
        if test == "shoved" and step in shoves:
            data.qvel[simulation.root_dof:simulation.root_dof + 2] += .15 * np.array(
                [math.cos(shoves[step]), math.sin(shoves[step])])
        for _ in range(SUBSTEPS):
            simulation.physics_step()
            power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
            for pair in data.contact.geom[:data.ncon]:
                if touched is None and simulation.bar in pair:
                    touched = round(now, 2)
                    part = model.geom(int(pair[0] if pair[1] == simulation.bar else pair[1])).name
        if limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round(now, 2)
        if -PAST < distance < AHEAD - .05 and mine:
            tops.append(highest(model, data, simulation.bar)[0])
            aside = max(aside, abs(float(data.qpos[root + 1])))
        path.append(x)
        if record is not None:
            record.append(data.qpos[root:root + 21].copy())
        if data.xmat[trunk][8] < .5 or data.qpos[root + 2] < .045:
            fell = True
            break
    simulation.session = simulation.own
    still = float(np.linalg.norm(data.qvel[simulation.root_dof:simulation.root_dof + 6]))
    standing = bool(not fell and stopped is not None and data.xmat[trunk][8] > .95 and still < .3
                    and highest(model, data, simulation.bar)[0] > .27)
    result = dict(seed=seed, passed=standing and touched is None and aside < ROOM, aside=round(aside, 3), touched_s=touched, touched_with=part, fell=fell,
                  got_past=stopped is not None, ended_standing=standing, limp_reflex_s=limp,
                  seconds=round(len(path) * CONTROL_DT, 2), motor_watts=round(float(np.mean(power)), 2))
    if tops:
        result["highest_mm"] = round(1000 * max(tops), 1)
    if stopped:
        result["speed"] = round((START + BEHIND) / (stopped - HOLD), 3)
    return result


def summarize(trials):
    summary = {name: sum(t[key] for t in trials) for name, key in (
        ("passed", "passed"), ("fell", "fell"), ("got_past", "got_past"), ("ended_standing", "ended_standing"))}
    summary["touched"] = sum(t["touched_s"] is not None for t in trials)
    summary["too_far_aside"] = sum(t["aside"] >= ROOM for t in trials)
    summary["reflex_never_tripped"] = sum(t["limp_reflex_s"] is None for t in trials)
    for name in ("highest_mm", "aside", "speed", "motor_watts"):
        values = [t[name] for t in trials if name in t]
        if values:
            summary[name] = round(float(np.median(values)), 3)
    return dict(trials=len(trials)) | summary


def _job(job):
    return run(*job[:4], margin=job[4])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--walking", action="store_true", help="test Hiwonder's walking policy instead")
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--heights", type=float, nargs="+", default=HEIGHTS, help="heights of the bar, metres")
    parser.add_argument("--margin", type=float, default=MARGIN, help="how much lower than the bar to aim, metres")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    policy = WALKING if args.walking else args.policy
    load(policy)  # Load once and fork, so that the workers share the model.
    report = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            for height in args.heights:
                trials = list(pool.map(_job, [(policy, test, args.seed + i, height, args.margin) for i in range(args.trials)]))
                report[f"{test}, {100 * height:g} cm"] = dict(summary=summarize(trials), trials=trials)
                print(f"{test:15s} {100 * height:4.1f} cm", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            policy="Hiwonder walking.onnx" if args.walking else policy.name, first_seed=args.seed, simulation=True,
            results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
