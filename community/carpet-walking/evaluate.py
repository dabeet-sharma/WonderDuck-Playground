"""Compare walking policies on a hard floor and on simulated carpet, in plain CPU MuJoCo.

    uv run python community/carpet-walking/evaluate.py

Each trial walks straight for ten seconds with its own floor friction, speed,
motor delay, start tilt and foot asymmetry. A steering command holds the
heading, as an operator would. Commands to the motors are smoothed the way the
robot's own software does it by default. The carpet is the one frankfeigit
trained on: feet that sink in, drag from the pile, and a backward push from the
short heel. It has not been compared with a real carpet.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.wonderduck.infer_velocity import CONTROL_DT, PHYSICS_DT, VelocitySimulation, parse_args
from mjlab_microduck.wonderduck.infer_velocity import __file__ as PACKAGE_FILE

HERE = Path(__file__).resolve().parent
POLICIES = {
    "Hiwonder walking": Path(PACKAGE_FILE).parent / "teachers/walking.onnx",
    "Carpet v6": HERE / "policy/wonderduck_carpet_v6_2250.onnx",
}
# Contact time constant in seconds. Training covers 0.035 to 0.068.
SURFACES = {"hard": .02, "low": .035, "thick": .05, "deep": .068}
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
SOLES = ("left_foot_collision", "right_foot_collision")
FEET = SOLES + ("left_foot_upper_collision", "right_foot_upper_collision")
LEGS_ALPHA, HEAD_ALPHA = .7, .5
SOLE_LEVER, YAW_DRAG = .012, .08
MAX_TILT_DEG = 55.
SETTLE = 2.


class Carpet:
    """The carpet of tasks/wonderduck_carpet_env_cfg.py for one CPU robot."""

    def __init__(self, sim, time_constant, rng):
        self.model, self.data = sim.model, sim.data
        self.soft = time_constant > .02
        plush = np.clip((time_constant - .02) / .048, 0., 1.)
        asymmetry = 1. + rng.uniform(-.08, .08, 2) * self.soft
        for index, name in enumerate(FEET):
            geom = self.model.geom(name)
            geom.priority = 2
            geom.solref = [max(.02, time_constant * asymmetry[index % 2]), 1. + .175 * self.soft]
            geom.solimp = [.9 - .24 * plush, .95 - .02 * plush, .001 + .008 * plush, .5, 2.]
        mix = np.clip((time_constant - .035) / .033, 0., 1.)
        self.pile = .008 + mix * .008
        self.viscous, self.coulomb = 1.2 + mix * 2., .25 + mix * .5
        self.heel = .03 + mix * .06
        self.trunk = sim.trunk
        self.geoms = [self.model.geom(name).id for name in SOLES]
        self.sites = [self.model.site(f"{side}_foot").id for side in ("left", "right")]
        self.vertices = []
        for geom in self.geoms:
            mesh = self.model.mesh(int(self.model.geom_dataid[geom]))
            start = int(mesh.vertadr[0])
            self.vertices.append(self.model.mesh_vert[start:start + int(mesh.vertnum[0])])

    def heights(self):
        return np.array([(vertices @ self.data.geom_xmat[geom].reshape(3, 3)[2]).min() + self.data.geom_xpos[geom, 2]
                         for geom, vertices in zip(self.geoms, self.vertices)])

    def apply(self):
        """Pile drag on both feet and the heel's backward torque on feet that carry weight."""
        if not self.soft:
            return
        raw = self.heights()
        height = raw - min(raw.min(), 0.)
        immersion = np.clip((self.pile - height) / self.pile, 0., 1.) ** 1.5
        velocity = np.zeros(6)
        for foot, (geom, site) in enumerate(zip(self.geoms, self.sites)):
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            planar = velocity[3:5]
            speed = np.linalg.norm(planar)
            force = -immersion[foot] * (
                self.viscous * planar + self.coulomb * math.tanh(speed / .04) * planar / (speed + 1e-6))
            force = np.clip(force, -4.5, 4.5)
            torque = np.array([force[1] * SOLE_LEVER, -force[0] * SOLE_LEVER, -immersion[foot] * YAW_DRAG * velocity[2]])
            if height[foot] < .004:
                torque -= self.heel * self.data.xmat[self.trunk].reshape(3, 3)[:, 1]
            self.data.xfrc_applied[self.model.geom_bodyid[geom]] = [*force, 0., *torque]


@functools.lru_cache(maxsize=1)
def load(policy):
    """Build the simulator once per process, with the robot's command smoothing: legs 0.7, head 0.5."""
    sim = VelocitySimulation(parse_args(["velocity", str(policy), "--collision-profile", "walk"], replay=True))
    names = [sim.model.joint(int(joint)).name for joint in sim.model.actuator_trnid[:, 0]]
    alpha = np.array([HEAD_ALPHA if name in HEAD else LEGS_ALPHA for name in names])
    queue = sim.adapter.queue_targets

    def filtered(targets):
        old = targets if sim.smoothed is None else sim.smoothed
        sim.smoothed = alpha * targets + (1. - alpha) * old
        queue(sim.smoothed)

    sim.adapter.queue_targets = filtered
    sim.smoothed = None
    return sim


def simulate(policy, surface, direction, seed, *, seconds=10., on_step=None):
    """Walk once and return the outcome."""
    rng = np.random.default_rng(seed)
    friction, speed = rng.uniform(.6, 1.5), rng.uniform(.12, .22) * direction
    pitch, roll = np.radians([rng.uniform(-5., 5.), rng.uniform(-2.5, 2.5)])
    sim = load(policy)
    # Motor delay in physics steps, over the range of the exported calibration.
    sim.adapter.lag = int(rng.integers(3, 7))
    sim.smoothed = None
    sim.reset()
    model, data = sim.model, sim.data
    carpet = Carpet(sim, SURFACES[surface], rng)
    for name in FEET:
        model.geom(name).friction[0] = friction
    root = sim.root_qpos
    mujoco.mju_euler2Quat(data.qpos[root + 3:root + 7], np.array([roll, pitch, 0.]), "xyz")
    mujoco.mj_forward(model, data)

    fell, sink, start = False, [], None
    for step in range(round(seconds / CONTROL_DT)):
        rotation = data.xmat[sim.trunk].reshape(3, 3)
        heading = math.atan2(rotation[1, 0], rotation[0, 0])
        sim.set_velocity((speed, 0., np.clip(-1.5 * heading, -.6, .6)))
        sim.control_step()
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            carpet.apply()
            sim.physics_step()
        if on_step is not None:
            on_step(sim, step)
        sink.append(-carpet.heights().min())
        if start is None and data.time >= SETTLE - 1e-9:
            start = data.qpos[root]
        if math.degrees(math.acos(np.clip(data.xmat[sim.trunk][8], -1., 1.))) > MAX_TILT_DEG:
            fell = True
            break
    result = dict(seed=seed, fell=fell, seconds=round((step + 1) * CONTROL_DT, 2), command=round(speed, 3),
                  friction=round(friction, 3), sink_mm=round(1000. * float(np.median(sink)), 1))
    if not fell:
        result["speed"] = round(float(data.qpos[root] - start) / (seconds - SETTLE), 3)
    return result


def _job(job):
    return simulate(*job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, action="append", default=[],
                        help="Also test this ONNX walking policy; may be repeated")
    parser.add_argument("--surfaces", nargs="+", choices=SURFACES, default=list(SURFACES))
    parser.add_argument("--trials", type=int, default=20, help="Trials per surface and direction")
    parser.add_argument("--workers", type=int, default=3, help="Each needs about 3 GB of memory")
    parser.add_argument("--json", type=Path, help="Also write every trial to this file")
    args = parser.parse_args()
    policies = POLICIES | {path.stem: path for path in args.policy}
    report = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name, path in policies.items():
            for surface in args.surfaces:
                for direction, sign in (("forward", 1), ("backward", -1)):
                    trials = list(pool.map(_job, [(path, surface, sign, seed) for seed in range(args.trials)]))
                    standing = [trial for trial in trials if not trial["fell"]]
                    kept = [trial["speed"] / trial["command"] for trial in standing]
                    print(f"{surface:5s} {direction:8s} {name:17s} up {len(standing):3d}/{len(trials)}, "
                          f"sink {np.median([trial['sink_mm'] for trial in trials]):4.1f} mm, speed "
                          + (f"{100 * np.mean(kept):.0f}% of the command" if kept else "-"), flush=True)
                    report.append(dict(policy=name, surface=surface, direction=direction, trials=trials))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(dict(seconds=10., results=report), indent=1) + "\n")


if __name__ == "__main__":
    main()
