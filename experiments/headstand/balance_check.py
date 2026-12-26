"""Can the WonderDuck physically balance on its head? A check without training.

Simulates the goal pose with Hiwonder's fitted motor model and command delay,
fits a linear motion model to small random movements, and balances with the
matching linear-quadratic feedback. This is evidence that the pose can be held.
It is not the trained policy, and it starts already upside down.

    uv run python experiments/headstand/balance_check.py fit
    uv run python experiments/headstand/balance_check.py eval
    MUJOCO_GL=egl uv run python experiments/headstand/balance_check.py video
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

from bam.mujoco import MujocoController
import mujoco
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.spatial.transform import Rotation

from mjlab_microduck.wonderduck.cpu_actuator import load_wonderduck_model
from mjlab_microduck.wonderduck.headstand_pose import GOAL_PITCH, GOAL_POSE, HEAD_GEOMS
from mjlab_microduck.wonderduck.robot.resources import SCENE_XML, VISUAL_SCENE_XML
from mjlab_microduck.wonderduck.robot.wonderduck_contact import add_ground_contacts

HERE = Path(__file__).resolve().parent
GAINS = HERE / "eval" / "balance_gains.json"
RESULTS = HERE / "eval" / "balance_check.json"
VIDEO = HERE / "media" / "balance_check.mp4"

JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
HY, HR, HP, NECK, HEAD, ROLL = 0, 1, 2, 5, 6, 8
RIGHT = 9
CONTROL_DT, SUBSTEPS, PHYSICS_DT = 0.02, 4, 0.005
VOLTAGE, FIRMWARE_KP = 7.7, 15.0
# Targets that cancel gravity sag at the goal pose: hip, neck, head pitch.
SAG = {HP: -0.008, 3: -0.003, NECK: -0.218, HEAD: -0.084}


def _friction_constraint():
    """Read training's stiff friction constants from the playback script."""
    text = (HERE.parents[1] / "scripts" / "infer_policy.py").read_text().splitlines()
    values = {}
    for line in text:
        if line.startswith("BAM_STIFF_"):
            name, value = line.split("=", 1)
            values[name.strip()] = json.loads(
                value.split("#")[0].strip().replace("(", "[").replace(")", "]"))
    return values["BAM_STIFF_SOLREF_FRICTION"], values["BAM_STIFF_SOLIMP_FRICTION"]


class Headstand:
    def __init__(self, scene=SCENE_XML):
        motor = load_wonderduck_model(FIRMWARE_KP, VOLTAGE, None)
        spec = add_ground_contacts(mujoco.MjSpec.from_file(str(scene)))
        # The display meshes take over 3 GB per process and do not affect physics.
        for geom in list(spec.geoms):
            if geom.name != "ground" and not (geom.contype or geom.conaffinity):
                spec.delete(geom)
        used = {geom.meshname for geom in spec.geoms}
        for mesh in list(spec.meshes):
            if mesh.name not in used:
                spec.delete(mesh)
        spec.option.timestep = PHYSICS_DT
        limit = VOLTAGE * motor.kt.value / motor.R.value
        for actuator in spec.actuators:
            actuator.set_to_motor()
            actuator.forcelimited, actuator.forcerange = True, (-limit, limit)
            actuator.ctrllimited = False
            actuator.gear = [1.0, 0, 0, 0, 0, 0]
        solref, solimp = _friction_constraint()
        for joint in spec.joints:
            if joint.name in JOINTS:
                joint.damping, joint.frictionloss = np.zeros((3, 1)), 0.0
                joint.solref_friction, joint.solimp_friction = solref, solimp
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        self.motor = MujocoController(motor, list(JOINTS), model, self.data)
        self.q = np.array([model.jnt_qposadr[model.joint(name).id] for name in JOINTS])
        self.v = np.array([model.jnt_dofadr[model.joint(name).id] for name in JOINTS])
        self.goal = np.array([GOAL_POSE[name] for name in JOINTS])
        self.targets = self.goal.copy()
        for index, value in SAG.items():
            self.targets[index] += value
            if index < NECK:
                self.targets[index + RIGHT] -= value
        self.floor = model.geom("ground").id
        self.head = {model.geom(name).id for name in HEAD_GEOMS}
        self.points = [(geom, self._mesh(geom)) for geom in self.head]

    def _mesh(self, geom):
        mesh = self.model.geom_dataid[geom]
        start = self.model.mesh_vertadr[mesh]
        return self.model.mesh_vert[start:start + self.model.mesh_vertnum[mesh]]

    def reset(self, rng):
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        data.qpos[self.q] = self.goal + rng.normal(0, 0.02, 14)
        angles = [GOAL_PITCH + rng.normal(0, 0.03), rng.normal(0, 0.03)]
        data.qpos[3:7] = Rotation.from_euler("yx", angles).as_quat()[[3, 0, 1, 2]]
        mujoco.mj_kinematics(model, data)
        lowest = min((points @ data.geom_xmat[geom].reshape(3, 3).T)[:, 2].min()
                     + data.geom_xpos[geom][2] for geom, points in self.points)
        data.qpos[2] -= lowest - 0.0003
        data.qvel[3:6] = rng.normal(0, 0.2, 3)
        mujoco.mj_forward(model, data)
        self.motor.last_ts = 0.0
        self.motor._prev_motor_torque[:] = 0.0
        self.motor.model.actuator.q_target_smooth = None

    def gravity(self):
        return -self.data.xmat[1].reshape(3, 3)[2]

    def state(self):
        """Sideways then front-back state, all measurable on the robot."""
        q, v = self.data.qpos[self.q] - self.goal, self.data.qvel[self.v]
        gravity, rate = self.gravity(), self.data.qvel[3:6]
        sideways = [gravity[1], rate[0], q[ROLL], v[ROLL], (q[HR] + q[HR + RIGHT]) / 2,
                    (v[HR] + v[HR + RIGHT]) / 2, (q[HY] + q[HY + RIGHT]) / 2,
                    (v[HY] + v[HY + RIGHT]) / 2]
        forward = [gravity[0] - np.sin(GOAL_PITCH), rate[1], (q[HP] - q[HP + RIGHT]) / 2,
                   (v[HP] - v[HP + RIGHT]) / 2, q[NECK], v[NECK], q[HEAD], v[HEAD]]
        return np.array(sideways), np.array(forward)

    def fallen(self):
        if self.gravity()[2] < 0.75:
            return True
        pairs = self.data.contact.geom[:self.data.ncon]
        touching = pairs[(pairs == self.floor).any(axis=1)]
        return not set(touching.ravel().tolist()) <= self.head | {self.floor}


_SIM = None


def rollout(job):
    """Return seconds held, regression inputs and outputs, and the motion."""
    global _SIM
    seed, seconds, gains, excitation, push = job
    sim = _SIM = _SIM or Headstand()
    rng = np.random.default_rng(seed)
    sim.reset(rng)
    delay = [sim.targets] * int(rng.integers(3, 7))
    history, bias, noise = np.zeros((2, 6)), rng.normal(0, 0.015, 2), np.zeros(6)
    inputs, outputs, motion, held = [], [], [], 0
    for step in range(round(seconds / CONTROL_DT)):
        sideways, forward = sim.state()
        sideways[0] += bias[0]
        forward[0] += bias[1]
        if excitation and step % 4 == 0:
            noise = rng.normal(0, excitation, 6)
        a = np.r_[sideways, history[1, :3], history[0, :3]]
        b = np.r_[forward, history[1, 3:], history[0, 3:]]
        u = np.clip(-np.r_[gains[0] @ a, gains[1] @ b] + noise, -0.7, 0.7)
        inputs.append(np.r_[a, u[:3], b, u[3:]])
        history = np.array([history[1], u])
        target = sim.targets.copy()
        target[ROLL] += u[0]
        target[[HR, HR + RIGHT]] += u[1]
        target[[HY, HY + RIGHT]] += u[2]
        target[[HP, HP + RIGHT]] += [u[3], -u[3]]
        target[NECK] += u[4]
        target[HEAD] += u[5]
        if push and step == 100:
            sim.data.qvel[:2] += rng.normal(0, push, 2)
        for _ in range(SUBSTEPS):
            delay.append(target)
            sim.motor.q_target[:] = delay.pop(0)
            sim.motor.update()
            mujoco.mj_step(sim.model, sim.data)
        outputs.append(np.concatenate(sim.state()))
        motion.append(sim.data.qpos.copy())
        if sim.fallen():
            break
        held += 1
    return held * CONTROL_DT, np.array(inputs), np.array(outputs), np.array(motion)


def feedback(inputs, outputs, weights):
    design = np.c_[inputs, np.ones(len(inputs))]
    ridge = 1e-6 * len(inputs) * np.eye(design.shape[1])
    fit = np.linalg.solve(design.T @ design + ridge, design.T @ outputs)[:-1].T
    a, b = np.zeros((14, 14)), np.zeros((14, 3))
    a[:8], b[:8] = fit[:, :14], fit[:, 14:]
    b[8:11], a[11:14, 8:11] = np.eye(3), np.eye(3)
    p = solve_discrete_are(a, b, np.diag(np.r_[weights, np.full(6, 1e-3)]), np.eye(3))
    return np.linalg.solve(np.eye(3) + b.T @ p @ b, b.T @ p @ a)


def fit(pool):
    gains, inputs, outputs = np.zeros((2, 3, 14)), [], []
    for round_ in range(5):
        jobs = [(1000 * round_ + i, 1.5 if round_ < 3 else 3.0, gains, 0.1, 0.0)
                for i in range(120)]
        for _, x, y, _ in pool.map(rollout, jobs, chunksize=4):
            near = (np.abs(x[:, 0]) < 0.3) & (np.abs(y[:, 0]) < 0.35)
            inputs.append(x[near])
            outputs.append(y[near])
        x, y = np.concatenate(inputs[-360:]), np.concatenate(outputs[-360:])
        gains = np.array([
            feedback(x[:, :17], y[:, :8], [20, .2, 2, .02, 2, .02, 2, .02]),
            feedback(x[:, 17:], y[:, 8:], [20, .2, 1, .02, 1, .02, 1, .02])])
        print(f"fit round {round_ + 1}/5: {len(x)} samples", flush=True)
    GAINS.write_text(json.dumps(gains.round(5).tolist()) + "\n")


def evaluate(pool, trials):
    gains, first = np.array(json.loads(GAINS.read_text())), 900000
    result = dict(source="simulation", controller="linear feedback, not a trained policy",
                  start="already in the headstand pose", seconds=10.0, trials=trials,
                  seeds=[first, first + trials - 1], conditions={})
    for label, active, push in (("no feedback", 0.0, 0.0), ("feedback", 1.0, 0.0),
                                ("feedback, 5 cm/s push", 1.0, 0.05),
                                ("feedback, 10 cm/s push", 1.0, 0.10)):
        jobs = [(first + i, 10.0, gains * active, 0.0, push) for i in range(trials)]
        held = np.array([out[0] for out in pool.imap(rollout, jobs)])
        result["conditions"][label] = dict(
            held_full_time=int((held > 9.99).sum()), median_s=round(float(np.median(held)), 2),
            shortest_s=round(float(held.min()), 2))
        print(label, result["conditions"][label], flush=True)
    RESULTS.write_text(json.dumps(result, indent=2) + "\n")


def render(motion):
    """Draw the motion with the detailed display meshes."""
    spec = mujoco.MjSpec.from_file(str(VISUAL_SCENE_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
    model = spec.compile()
    data, camera, option = mujoco.MjData(model), mujoco.MjvCamera(), mujoco.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    camera.distance, camera.elevation, camera.azimuth = 0.62, -10, 140
    frames = []
    with mujoco.Renderer(model, 720, 960) as renderer:
        # The detailed meshes are slow to draw more than once on a CPU.
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        for qpos in motion:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            camera.lookat[:] = [0.0, 0.0, 0.13]
            renderer.update_scene(data, camera, option)
            frames.append(renderer.render())
    return frames


def video(seed):
    import mediapy

    gains = np.array(json.loads(GAINS.read_text()))
    held, _, _, motion = rollout((seed, 8.0, gains, 0.0, 0.05))
    frames = render(motion[::2])  # 50 Hz control, 25 frames per second
    VIDEO.parent.mkdir(exist_ok=True)
    mediapy.write_video(str(VIDEO), frames, fps=25)
    print(f"seed {seed}: held {held:.2f} s, wrote {VIDEO}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("fit", "eval", "video"))
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--seed", type=int, default=900001)
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args()
    if args.action == "video":
        return video(args.seed)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        fit(pool) if args.action == "fit" else evaluate(pool, args.trials)


if __name__ == "__main__":
    main()
