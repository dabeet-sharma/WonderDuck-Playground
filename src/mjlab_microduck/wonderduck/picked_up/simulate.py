"""CPU simulation of a WonderDuck that a person picks up and puts down.

The robot side mirrors the onboard runtime: the standing and walking networks
are chosen by the size of the velocity command, a one-shot skill replaces them
while it runs, and the reaction only sees what ``robot.subscribe`` publishes.
The person is a compliant six-axis grip on the trunk or on the head.
"""

import argparse
from collections import deque
import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from ..infer_velocity import CONTROL_DT, PHYSICS_DT, VelocitySimulation, load_session, parse_args
from .reaction import SKILL_SECONDS, SKILLS

TEACHERS = Path(__file__).resolve().parents[1] / "teachers"
STANDING_THRESHOLD = .05
MOUTH_INDEX = 9
# HX servos report load as thousandths of full motor drive.
LOAD_FULL_SCALE = 1000.
# How recently the runtime must have been asked for a skill to repeat it.
CHAIN_WINDOW = .15


class Hand:
    """A compliant grip that follows a scripted pose and can let go."""

    def __init__(self, model, data, body, stiffness=250., turn_stiffness=1.5):
        self.model, self.data = model, data
        self.body = model.body(body).id
        self.root = model.body("trunk_base").id
        self.mass = float(model.body_subtreemass[self.root])
        self.k, self.kr = stiffness, turn_stiffness
        self.c = 2. * math.sqrt(stiffness * self.mass)
        self.cr = .06 * math.sqrt(turn_stiffness)
        self.holding = False
        self.offset = np.zeros(3)
        self.tilt = np.zeros(3)

    def grab(self):
        self.holding = True
        self.start = self.data.xpos[self.body].copy()
        self.start_quat = self.data.xquat[self.body].copy()
        self.offset[:] = 0.
        self.tilt[:] = 0.

    def release(self):
        self.holding = False
        self.data.xfrc_applied[self.body] = 0.

    def apply(self):
        if not self.holding:
            return
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.body, velocity, 0)
        force = self.k * (self.start + self.offset - self.data.xpos[self.body]) - self.c * velocity[3:]
        # The hand carries the duck's weight as it takes hold of it.
        force[2] += self.mass * 9.81 * min(1., max(0., self.offset[2] / .01))
        angle = float(np.linalg.norm(self.tilt))
        turn, goal, inverse, error = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
        axis = self.tilt / angle if angle > 1e-9 else np.array([1., 0., 0.])
        mujoco.mju_axisAngle2Quat(turn, axis, angle)
        mujoco.mju_mulQuat(goal, turn, self.start_quat)
        mujoco.mju_negQuat(inverse, self.data.xquat[self.body])
        mujoco.mju_mulQuat(error, goal, inverse)
        rotation = np.zeros(3)
        mujoco.mju_quat2Vel(rotation, error, 1.)
        torque = np.clip(self.kr * rotation - self.cr * velocity[:3], -.6, .6)
        self.data.xfrc_applied[self.body, :3] = np.clip(force, -25., 25.)
        self.data.xfrc_applied[self.body, 3:] = torque


class Skill:
    """A skill network with recurrent state, run the way the robot runs it."""

    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = {name: np.zeros((1, 1, 1), np.float32) for name in ("h_in", "c_in")}

    def act(self, observation):
        action, self.state["h_in"], self.state["c_in"] = self.session.run(
            ["actions", "h_out", "c_out"], {"obs": observation, **self.state})
        return action[0]


class PickUpSimulation(VelocitySimulation):
    """One robot with interchangeable networks and runtime-style telemetry."""

    def __init__(self, *, seed=0, randomize=True, skill=None, lowpass=1., grip="trunk_base"):
        args: argparse.Namespace = parse_args(["--standing", str(TEACHERS / "standing.onnx"), "--delay", "4"])
        super().__init__(args)
        self.networks = {"stand": self.session, "walk": load_session(TEACHERS / "walking.onnx")}
        # ``skill`` is the folder that tantrum.export wrote.
        self.skills = {name: Skill(Path(skill) / f"{name}.onnx") for name in SKILLS} if skill else {}
        self.accepts_velocity = True
        self.set_limits((.4, .3, 1.))
        self.nominal = {name: getattr(self.model, name).copy()
                        for name in ("body_mass", "geom_friction", "dof_frictionloss", "dof_damping")}
        self.nominal_kp = self.motor.model.actuator.kp
        self.restart(seed=seed, randomize=randomize, lowpass=lowpass, grip=grip)

    def restart(self, *, seed=0, randomize=True, lowpass=1., grip="trunk_base"):
        """Begin again as another robot. Reuses the compiled model, which is slow to build."""
        rng = self.rng = np.random.default_rng(seed)
        for name, value in self.nominal.items():
            getattr(self.model, name)[:] = value
        actuator = self.motor.model.actuator
        actuator.kp, actuator.vin = self.nominal_kp, 7.7
        self.adapter.lag, self.latency, grip_strength = 4, 2, ()
        if randomize:
            self.adapter.lag = int(rng.integers(3, 7))
            self.latency = int(rng.integers(1, 5))
            actuator.vin = float(rng.uniform(7., 8.3))
            # A softer or stiffer servo changes how far the legs sag under load.
            actuator.kp *= rng.uniform(.8, 1.1)
            self.model.body_mass[:] *= rng.uniform(.93, 1.10)
            self.model.geom_friction[:, 0] *= rng.uniform(.6, 1.2)
            grip_strength = (rng.uniform(150., 500.), rng.uniform(.8, 3.))
        torque = actuator.vin * self.motor.model.kt.value / self.motor.model.R.value
        self.model.actuator_forcerange[:] = -torque, torque
        mujoco.mj_setConst(self.model, self.data)
        self.noise = 1. if randomize else 0.
        self.gyro_bias = self.noise * rng.normal(0., .01, 3)
        self.load_bias = self.noise * rng.normal(0., 4., 14)
        self.load_gain = 1. + self.noise * rng.normal(0., .08, 14)
        self.lowpass = lowpass
        for network in self.skills.values():
            network.reset()
        self.skill = None
        self.skill_left = self.skill_asked = 0.
        self.pending = deque()
        self.mouth = 0.
        self.label = "stand"
        self.drive = np.zeros(14)
        self.targets = self.adapter.home.astype(float).copy()
        self.data.xfrc_applied[:] = 0.
        self.target_velocity[:] = 0.
        self.reset()
        self.hand = Hand(self.model, self.data, grip, *grip_strength)

    def request(self, commands):
        """Queue reaction commands behind a delay of one to four control periods."""
        self.pending.append((self.data.time + self.latency * CONTROL_DT, commands))

    def _serve(self):
        """Apply queued commands with the runtime's rules for repeating a skill."""
        while self.pending and self.pending[0][0] <= self.data.time + 1e-9:
            for method, params in self.pending.popleft()[1]:
                if method == "robot.do" and not self.fallen():
                    self.skill_asked = CHAIN_WINDOW
                    if self.skill is None:
                        self.skill, self.skill_left = params["skill"], SKILL_SECONDS
                elif method == "robot.stop":
                    self.skill = None
                    self.last_action[:] = 0.  # the runtime forgets it on a stop
                    self.set_velocity((0., 0., 0.))
                elif method == "robot.mouth":
                    self.mouth = params["open"]
        if self.skill is not None and self.skill_left <= 0.:
            if self.skill_asked > 0.:
                self.skill_left = SKILL_SECONDS
                self.skills[self.skill].reset()
            else:
                self.skill = None
        self.skill_left -= CONTROL_DT
        self.skill_asked -= CONTROL_DT

    def fallen(self):
        return self.upright() < .5

    def control_step(self):
        self._serve()
        twist = float(np.linalg.norm(self.target_velocity))
        self.label = self.skill or ("walk" if twist > STANDING_THRESHOLD else "stand")
        self.velocity += .2 * (self.target_velocity - self.velocity)
        mujoco.mj_forward(self.model, self.data)
        self.adapter.sample_observations()
        observation = self.observations()
        if self.label != "walk":
            observation[0, 48:61] = 0.
        if self.skill:
            action = self.skills[self.skill].act(observation)
        else:
            session = self.networks[self.label]
            action = session.run(None, {session.get_inputs()[0].name: observation})[0][0]
        self.last_action[:] = action
        targets = self.adapter.action_targets(action, 1., output_lowpass_alpha=self.lowpass)
        targets = np.clip(targets, *self.target_bounds.T)
        self.targets = targets[self.adapter.policy_to_actuator].astype(float)
        self.adapter.queue_targets(targets)

    def physics_step(self):
        self.hand.apply()
        super().physics_step()
        order = self.adapter.policy_to_actuator
        torque = self.data.ctrl[self.motor.act_indexes][order]
        speed = self.adapter.encoder_velocities()
        motor = self.motor.model
        volts = torque * motor.R.value / motor.kt.value + motor.kt.value * speed
        self.drive = volts / motor.actuator.vin

    def step(self):
        """Advance one 20 ms control period."""
        self.control_step()
        for _ in range(round(CONTROL_DT / PHYSICS_DT)):
            self.physics_step()

    def telemetry(self):
        """The fields of a ``robot.state`` frame that the reaction reads."""
        noise = lambda size, scale: self.noise * self.rng.normal(0., scale, size)
        with_mouth = lambda values: np.insert(np.asarray(values, float), MOUTH_INDEX, 0.).tolist()
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        gravity = -rotation[2] + noise(3, .005)
        load = np.abs(self.drive * LOAD_FULL_SCALE * self.load_gain + self.load_bias + noise(14, 6.))
        return {
            "t": float(self.data.time),
            "policy": self.label,
            "joints": with_mouth(self.adapter.encoder_positions() + noise(14, .002)),
            "targets": with_mouth(self.targets),
            "velocities": with_mouth(self.adapter.encoder_velocities() + noise(14, .05)),
            "currents_ma": with_mouth(np.round(load)),
            "imu": {"gyro": (self.adapter.body_gyro() + self.gyro_bias + noise(3, .02)).tolist()},
            "safety": {"fallen": bool(gravity[2] > -.5), "limp": False, "gravity": gravity.tolist()},
        }

    def feet_on_ground(self):
        """Ground truth, never given to the reaction: total floor force on the robot, N."""
        total, force = 0., np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            bodies = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if 0 in bodies and bodies.any():
                mujoco.mj_contactForce(self.model, self.data, index, force)
                total += abs(force[0])
        return total

    def upright(self):
        return self.data.xmat[self.trunk].reshape(3, 3)[2, 2]
