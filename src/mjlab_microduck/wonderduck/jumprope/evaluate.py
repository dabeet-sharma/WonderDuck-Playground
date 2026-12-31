"""Test the jump rope policy on random robots, one at a time, with a rope that hits them if they miss.

    uv run python -m mjlab_microduck.wonderduck.jumprope.evaluate --out result.json

This uses the repository's replay simulator, not the fast one it was trained in. One attempt:
Hiwonder's standing policy holds the duck, the rope starts to turn and the skipping policy
takes over, the rope passes ten times and parks, and the standing policy holds the duck for
two more seconds. It counts as done only if the rope never touched the duck and the duck
stands still at the end. Each trial has its own battery voltage, motor delay, floor grip,
weight, starting tilt, rope speed, place of the rope and sensor errors.

The policy is told the rope's angle and speed, how far the duck has turned (counted with the
gyro) and how far ahead of the rope's axis it stands. That last one would come from the depth
sensor in the head, which is not simulated: the true place is made late, coarse and a little wrong.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from ..flip.evaluate import FIRST_SEED, SUBSTEPS, load, randomize
from ..flip.task import TOUCH
from ..infer_velocity import CONTROL_DT, PHYSICS_DT
from ..pirouette.evaluate import floor_forces
from ..pirouette.task import Compass, gripping_feet, turn_since
from ..running.evaluate import LimpFall
from ..running.task import small_rotation
from .rope import JOINT, ROPE, TAU, Turner, add_rope
from .task import COSINE, PLACE, SETTLE, SINE, SPEED, TURNED, TURNS, Lookout, rope_inputs

POLICY = Path(__file__).resolve().parents[4] / "policies/jump-rope/policy.onnx"
TESTS = ("skip", "weak battery", "slippery floor", "shoved", "late rope angle", "slow rope", "fast rope")
SKIPS = 10
LEAD = 0.              # Seconds that the policy is told the rope is ahead of where it is, to try other timings.
SHOVE = .1             # m/s, sideways, every second.
WAIT = 1.              # Seconds of standing before the rope starts, more or less.
AFTERWARDS = 2.        # Seconds of standing at the end.


def scene(spec):
    gripping_feet(spec)
    add_rope(spec)


def rope_space(simulation):
    """The space between the rope and the nearest part of the duck, in metres, up to 3 cm."""
    model, data = simulation.model, simulation.data
    nearest = .03
    for rope in simulation.rope_middle:
        x, y, z = data.geom_xpos[rope]
        for part in simulation.parts:
            c = data.geom_xpos[part]
            if math.hypot(c[0] - x, c[2] - z) > model.geom_rbound[part] + .04 or abs(c[1] - y) > (
                    model.geom_rbound[part] + model.geom_rbound[rope] + .03):
                continue
            nearest = min(nearest, mujoco.mj_geomDistance(model, data, rope, part, .03, None))
    return nearest


def prepare(policy):
    simulation = load(policy, scene)
    model = simulation.model
    if not hasattr(simulation, "rope_middle"):
        rope = model.body(ROPE).id
        simulation.rope_middle = [g for g in range(model.ngeom) if model.geom_bodyid[g] == rope]
        simulation.parts = [g for g in range(model.ngeom) if model.geom_bodyid[g] not in (0, rope)]
        joint = model.joint(JOINT)
        simulation.rope_q, simulation.rope_v = joint.qposadr[0], joint.dofadr[0]
    return simulation


def run(policy, test, seed, *, skips=SKIPS, lead=None, record=None, go_on=False):
    """One attempt. Returns what happened. It ends when the rope touches the duck, unless told to ``go_on``."""
    lead = LEAD if lead is None else lead
    rng = np.random.default_rng(seed)
    simulation = prepare(policy)
    randomize(simulation, test, rng)
    model, data, root, trunk = simulation.model, simulation.data, simulation.root_qpos, simulation.trunk
    joints = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    sense = np.random.default_rng(seed + 10**6)
    gyro_scale, gyro_offset = sense.uniform(.98, 1.02, 3), sense.uniform(-.02, .02, 3)
    crooked, offset = small_rotation(sense, 1, 2.)[0], sense.uniform(-.01, .01, 14)
    # The duck does not stand exactly under the axis, and the angle it is told is a little off.
    data.qpos[root] += rng.uniform(-.008, .008)
    late = .02 if test == "late rope angle" else rng.uniform(-.005, .005)  # Seconds; negative is early.
    misread = rng.uniform(-.03, .03)
    turns = TURNS[0] if test == "slow rope" else TURNS[1] if test == "fast rope" else rng.uniform(1.45, 1.55)
    plain = type(simulation).observations.__get__(simulation)

    slow, before = sense.uniform() < .4, []  # On some robots the motion sensor is a policy step late.

    def observations():
        seen = plain().astype(float)
        before.append(seen[0, :6].copy())
        seen[0, :6] = before[-2] if slow and len(before) > 1 else before[-1]
        seen[0, :3] = crooked @ (seen[0, :3] * gyro_scale) + gyro_offset + sense.uniform(-.06, .06, 3)
        seen[0, 3:6] = crooked @ seen[0, 3:6] + sense.uniform(-.02, .02, 3)
        seen[0, 6:20] += offset + sense.uniform(-.01, .01, 14)
        seen[0, 20:34] += sense.uniform(-.25, .25, 14)
        return seen.astype(np.float32)

    simulation.observations = observations
    turner, lookout = Turner(1), Lookout(1, sense)
    lookout.restart(np.zeros(1, int), data.qpos[root])
    data.qpos[simulation.rope_q] = turner.angle[0]
    mujoco.mj_forward(model, data)
    begin = round((WAIT + rng.uniform(-.2, .2)) / CONTROL_DT)
    first = data.qpos[root:root + 2].copy()
    reflex, limp, parked, compass = LimpFall(), None, None, None
    cleared, space, closest, touched, fell = 0, [], .03, False, False
    peak, lean, wander, flight, longest, power = 0., 0., 0., 0., 0., []
    step = 0
    while parked is None or step < parked + SETTLE + round(AFTERWARDS / CONTROL_DT):
        if step == begin:
            turner.start([0], turns, skips)
        skipping = step >= begin and (parked is None or step < parked + SETTLE)
        simulation.session = simulation.flipping if skipping else simulation.standing
        mujoco.mj_forward(model, data)
        gyro = simulation.adapter.body_gyro() * gyro_scale + gyro_offset
        if compass is None:
            if step == begin:
                compass = Compass(-data.xmat[trunk].reshape(3, 3)[2])
        else:
            compass.update(gyro)
        simulation.body_command[:] = 0.
        order, ahead = np.zeros(3), lookout.look(data.qpos[[root]])[0]
        if skipping:
            order[PLACE - 48] = ahead
            seen = turner.angle[0] + (lead - late) * turner.speed[0] + misread
            for place, value in zip((SINE, COSINE, SPEED), rope_inputs(seen, turner.speed[0])):
                simulation.body_command[place - 55] = value
            simulation.body_command[TURNED - 55] = compass.turned
        if test == "shoved" and skipping and (step - begin) % 50 == 25:
            way = rng.uniform(0, TAU)
            data.qvel[:2] += SHOVE * np.array([math.cos(way), math.sin(way)])
        simulation.velocity = simulation.target_velocity = order
        simulation.clip_targets = True  # The robot's software holds targets inside the joints' travel.
        simulation.control_step()
        angle = turner.angle[0]
        speed, passed = turner.step(CONTROL_DT)
        for substep in range(SUBSTEPS):
            # A strong motor: the rope keeps its speed whatever it meets.
            data.qpos[simulation.rope_q], data.qvel[simulation.rope_v] = angle + substep * PHYSICS_DT * speed[0], speed[0]
            simulation.physics_step()
            closest = min(closest, rope_space(simulation))
            left, right, body = floor_forces(simulation)
            peak = max(peak, left, right)
            fell |= body > TOUCH
            flight = 0. if left + right > TOUCH else flight + PHYSICS_DT
            longest = max(longest, flight)
            if step >= begin:
                power.append(np.abs(data.ctrl * data.qvel[joints]).sum())
        touched |= closest <= 0
        if turner.angle[0] > .7 and turner.angle[0] < 3. and closest < .03:
            if step > begin + 10 and not touched:
                cleared += 1
                space.append(closest)
            closest = .03
        if record is not None:
            record.append(data.qpos.copy())
        lean = max(lean, math.acos(np.clip(data.xmat[trunk][8], -1, 1)))
        wander = max(wander, float(np.hypot(*(data.qpos[root:root + 2] - first))))
        if parked is None and step > begin + 5 and not turner.turning()[0]:
            parked = step + 1
        if skipping:
            reflex.ticks = 0
        elif limp is None and reflex.trips(-data.xmat[trunk].reshape(3, 3)[2], simulation.adapter.body_gyro()):
            limp = round(step * CONTROL_DT, 2)
        step += 1
        fell |= data.xmat[trunk][8] < .7
        if fell or touched and not go_on:
            break
    moving = float(np.linalg.norm(data.qvel[:6]))
    standing = bool(not fell and data.xmat[trunk][8] > .95 and moving < .5 and data.qpos[root + 2] > .09)
    _, turned = turn_since(data.qpos[None, root + 3:root + 7], 0.)
    return dict(
        seed=seed, done=bool(standing and parked is not None and not touched and cleared == skips), skips=cleared,
        touched=bool(touched), fell=bool(fell), standing=standing, limp_reflex_s=limp, turns_per_second=round(float(turns), 2),
        space_mm=round(1000 * float(np.median(space)), 1) if space else 0.,
        least_space_mm=round(1000 * min(space), 1) if space else 0.,
        airtime_s=round(longest, 3), away_cm=round(100 * wander, 1), turned_deg=round(math.degrees(turned[0]), 1),
        lean_deg=round(math.degrees(lean), 1), foot_force_n=round(float(peak), 1),
        mean_watts=round(float(np.mean(power)), 1) if power else 0.)


def summarize(trials):
    summary = dict(trials=len(trials), done=sum(t["done"] for t in trials), touched=sum(t["touched"] for t in trials),
                   fell=sum(t["fell"] for t in trials), skips_on_average=round(float(np.mean([t["skips"] for t in trials])), 1),
                   reflex_never_tripped=sum(t["limp_reflex_s"] is None for t in trials))
    for name in ("space_mm", "airtime_s", "away_cm", "lean_deg", "foot_force_n", "mean_watts"):
        summary[name] = round(float(np.median([t[name] for t in trials])), 3)
    summary["turned_deg"] = round(float(np.median([abs(t["turned_deg"]) for t in trials])), 1)
    return summary


def _job(job):
    *job, options = job
    return run(*job, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--skips", type=int, default=SKIPS)
    parser.add_argument("--lead", type=float, default=LEAD, help="tell the policy the rope is this many seconds ahead")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {}
    prepare(args.policy)  # Load once and fork, so that the workers share the model.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for test in args.tests:
            trials = list(pool.map(_job, [(args.policy, test, args.seed + i, dict(skips=args.skips, lead=args.lead)) for i in range(args.trials)]))
            report[test] = dict(summary=summarize(trials), trials=trials)
            print(f"{test:16s}", summarize(trials), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(policy=args.policy.name, first_seed=args.seed, skips=args.skips,
                                            simulation=True, results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
