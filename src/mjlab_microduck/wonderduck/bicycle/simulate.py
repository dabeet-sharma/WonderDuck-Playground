"""CPU simulation of the duck on its bicycle, with calibrated servos and sensor errors."""

from __future__ import annotations

from collections import deque
import math

from bam.mujoco import MujocoController
import mujoco
import numpy as np

from ..cpu_actuator import load_wonderduck_model
from ..robot.resources import SCENE_XML, home_joint_positions
from .model import CRANK, JOINTS, REAR_HUB, TRUNK_HEIGHT, WHEEL_RADIUS, Masses, add_bicycle
from .rider import YAW, Rider, pose

CONTROL_DT = 0.02
PHYSICS_DT = 0.0025
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)
VOLTAGE, FIRMWARE_KP = 7.7, 15.0
FALLEN = math.radians(35.0)
FRICTION_SOLREF, FRICTION_SOLIMP = (-5.0e4, -2.0e2), (0.99, 0.9999, 0.001, 0.5, 2.0)


def home_pose():
    home = home_joint_positions()
    return np.array([home[name] for name in JOINTS])


def physics_spec(scene=SCENE_XML, **bicycle):
    """The duck on its bicycle without display meshes, which cost gigabytes of memory."""
    spec = mujoco.MjSpec.from_file(str(scene))
    for geom in list(spec.geoms):
        if geom.name != "ground" and (geom.group == 2 or geom.group == 5):
            spec.delete(geom)
    for key in list(spec.keys):
        spec.delete(key)
    add_bicycle(spec, **bicycle)
    used = {geom.meshname for geom in spec.geoms}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
    return spec


class BicycleSimulation:
    """One duck on one bicycle. ``reset`` turns it into another, slightly different pair."""

    def __init__(self, *, side_wheel_gap=None, masses=Masses(), rider=None):
        self.home = home_pose()
        self.rider = rider or Rider(self.home)
        self.servo = load_wonderduck_model(FIRMWARE_KP, VOLTAGE, None)
        spec = physics_spec(side_wheel_gap=side_wheel_gap, masses=masses)
        spec.option.timestep = PHYSICS_DT
        for actuator in spec.actuators:
            actuator.set_to_motor()
            actuator.forcelimited, actuator.ctrllimited = True, False
            actuator.gear = [1.0, 0, 0, 0, 0, 0]
        for name in JOINTS:
            joint = spec.joint(name)
            joint.damping, joint.frictionloss = np.zeros((3, 1)), 0.0
            joint.solref_friction, joint.solimp_friction = FRICTION_SOLREF, FRICTION_SOLIMP
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        self.motor = MujocoController(self.servo, list(JOINTS), model, self.data)
        self.q = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        self.v = np.array([model.joint(name).dofadr[0] for name in JOINTS])
        self.trunk = model.body("trunk_base").id
        self.tires = [i for i in range(model.ngeom) if model.geom(i).name in ("bike_rear_tire", "bike_front_tire")]
        self.side = [i for i in range(model.ngeom) if "side_wheel" in model.geom(i).name]
        self.floor = model.geom("ground").id
        self.nominal = {name: getattr(model, name).copy() for name in (
            "body_mass", "body_inertia", "body_ipos", "geom_friction", "dof_frictionloss")}

    def reset(self, *, seed=0, randomize=True, speed=0.5, phase=None):
        model, data = self.model, self.data
        rng = self.rng = np.random.default_rng(seed)
        self.noise = float(randomize)
        spread = lambda low, high: float(rng.uniform(low, high)) if randomize else (low + high) / 2
        for name, value in self.nominal.items():
            getattr(model, name)[:] = value
        actuator = self.servo.actuator
        actuator.vin, actuator.kp = spread(7.1, 8.3), FIRMWARE_KP * spread(0.85, 1.15)
        limit = actuator.vin * self.servo.kt.value / self.servo.R.value
        model.actuator_forcerange[:] = -limit, limit
        scale = spread(0.92, 1.08)
        model.body_mass[:] *= scale
        model.body_inertia[:] *= scale
        if randomize:
            model.body_ipos[self.trunk] += rng.uniform(-1, 1, 3) * (0.006, 0.004, 0.006)
            model.geom_friction[self.tires, 0] *= rng.uniform(0.7, 1.2)
            for name in ("bike_rear_wheel", "bike_front_wheel", "bike_steer"):
                model.dof_frictionloss[model.joint(name).dofadr[0]] *= rng.uniform(0.5, 2.5)
        mujoco.mj_setConst(model, data)
        self.lag = int(rng.integers(6, 13)) if randomize else 9  # 15 to 30 ms
        self.tilt_bias = self.noise * rng.normal(0, math.radians(0.8), 2)
        self.gyro_bias = self.noise * rng.normal(0, 0.01, 3)

        mujoco.mj_resetData(model, data)
        phase = float(rng.uniform(-math.pi, math.pi)) if phase is None else phase
        data.qpos[self.q] = pose(phase)
        data.qpos[model.joint("bike_rear_wheel").qposadr[0]] = phase
        lean = self.noise * rng.normal(0, math.radians(1.0))
        data.qpos[:3] = 0.0, TRUNK_HEIGHT * math.sin(-lean) * 1.0, TRUNK_HEIGHT * math.cos(lean) + 0.0003
        data.qpos[3:7] = math.cos(lean / 2), math.sin(lean / 2), 0.0, 0.0
        data.qvel[0] = speed
        rate = speed / WHEEL_RADIUS
        for name in ("bike_rear_wheel", "bike_front_wheel"):
            data.qvel[model.joint(name).dofadr[0]] = rate
        data.qvel[self.v] = (pose(phase + 1e-4) - pose(phase - 1e-4)) / 2e-4 * rate
        data.qvel[3] = self.noise * rng.normal(0, 0.1)
        mujoco.mj_forward(model, data)
        self.motor.last_ts = 0.0
        self.motor._prev_motor_torque[:] = 0.0
        self.servo.actuator.q_target_smooth = None
        self.command = np.array([speed, 0.0, 0.0])
        self.action = pose(phase) - self.home
        self.old_speeds = data.qvel[self.v].copy()
        self.targets = deque([pose(phase)] * self.lag)
        if hasattr(self.rider, "reset"):
            self.rider.reset()
        return self

    # --- what the robot measures ---

    def lean(self):
        up = self.data.xmat[self.trunk].reshape(3, 3)[2]
        return math.atan2(up[1], up[2])

    def fallen(self):
        return abs(self.lean()) > FALLEN

    def observation(self):
        data, rng = self.data, self.rng
        noise = lambda size, scale: self.noise * rng.normal(0, scale, size)
        obs = np.zeros(61, np.float32)
        rotation = data.xmat[self.trunk].reshape(3, 3)
        obs[:3] = data.qvel[3:6] + self.gyro_bias + noise(3, 0.02)
        gravity = -rotation[2]
        gravity = gravity + np.cross([*self.tilt_bias, 0.0], gravity) + noise(3, 0.005)
        obs[3:6] = gravity
        obs[6:20] = data.qpos[self.q] - self.home + noise(14, 0.003)
        obs[20:34] = self.old_speeds + noise(14, 0.05)  # Hiwonder's software reports speeds a step late
        self.old_speeds = data.qvel[self.v].copy()
        obs[34:48] = self.action
        obs[48:51] = self.command
        return obs

    def step(self):
        """Advance one 20 ms control period."""
        self.action = np.asarray(self.rider.act(self.observation()), float).reshape(-1)
        target = self.home + self.action
        for _ in range(SUBSTEPS):
            self.targets.append(target)
            self.motor.q_target[:] = self.targets.popleft()
            self.motor.update()
            mujoco.mj_step(self.model, self.data)

    def side_wheels_touch(self):
        pairs = self.data.contact.geom[:self.data.ncon]
        return bool(np.isin(pairs, self.side).any())

    def push(self, speed):
        """Shove the whole duck and bicycle sideways."""
        self.data.qvel[1] += speed

    def pace(self):
        return float(self.data.xmat[self.trunk].reshape(3, 3)[:, 0] @ self.data.qvel[:3])
