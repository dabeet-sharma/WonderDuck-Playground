"""CPU simulation of the WonderDuck on its skateboard, with the fitted servos."""

import math

import mujoco
import numpy as np

from ..actuator.servo_controller import ServoController
from ..cpu_actuator import load_wonderduck_model
from ..robot.resources import SCENE_XML
from ..robot.wonderduck_contact import add_ground_contacts
from .board import DECK_TOP, WHEEL_RADIUS, add_skateboard

JOINTS = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
CONTROL_DT, SUBSTEPS, PHYSICS_DT = .02, 4, .005
VOLTAGE, FIRMWARE_KP = 7.7, 15.
FEET = ("left_foot_collision", "right_foot_collision")


def build_spec(scene=SCENE_XML):
    spec = add_ground_contacts(mujoco.MjSpec.from_file(str(scene)))
    add_skateboard(spec)
    return spec


class SkateSimulation:
    """The duck starts on the board facing world -y and rolls towards world +x."""

    def __init__(self):
        motor = load_wonderduck_model(FIRMWARE_KP, VOLTAGE, None)
        spec = build_spec()
        # The detailed display meshes take gigabytes and do not affect physics.
        for geom in list(spec.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH and not (geom.contype or geom.conaffinity):
                spec.delete(geom)
        used = {geom.meshname for geom in spec.geoms}
        for mesh in list(spec.meshes):
            if mesh.name not in used:
                spec.delete(mesh)
        limit = VOLTAGE * motor.kt.value / motor.R.value
        for actuator in spec.actuators:
            actuator.set_to_motor()
            actuator.forcelimited, actuator.forcerange = True, (-limit, limit)
            actuator.ctrllimited = False
            actuator.gear = [1., 0, 0, 0, 0, 0]
            joint = spec.joint(actuator.target)
            joint.damping, joint.frictionloss = np.zeros((3, 1)), 0.
            joint.solref_friction, joint.solimp_friction = (-5.e4, -2.e2), (.99, .9999, .001, .5, 2.)
        spec.option.timestep = PHYSICS_DT
        # Rolling on hard wheels needs the elliptic cone, or the board creeps.
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10.
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        self.motor = ServoController(motor, list(JOINTS), model, self.data, vin_drop_gain=0., vin_min=None)
        self.q = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        self.v = np.array([model.joint(name).dofadr[0] for name in JOINTS])
        self.range = np.array([model.joint(name).range for name in JOINTS])
        self.home = model.key("home").qpos[self.q].copy()
        self.height = float(model.key("home").qpos[2])
        self.trunk = model.body("trunk_base").id
        self.board = model.body("skateboard").id
        self.board_q = int(model.joint("skateboard").qposadr[0])
        self.board_v = int(model.joint("skateboard").dofadr[0])
        self.floor, self.deck = model.geom("ground").id, model.geom("deck").id
        self.robot_geoms = {g for g in range(model.ngeom)
                            if model.body_rootid[model.geom_bodyid[g]] == self.trunk}
        self.feet = {model.geom(name).id for name in FEET}
        self.nominal = {name: getattr(model, name).copy()
                        for name in ("body_mass", "geom_friction", "body_ipos", "jnt_stiffness", "dof_frictionloss")}
        self.wheels = [model.joint(j).dofadr[0] for j in range(model.njnt) if model.joint(j).name.endswith("_wheel")]
        self.trucks = [j for j in range(model.njnt) if model.joint(j).name.endswith("_steer")]
        self.lag = 4

    def reset(self, *, rng=None, pose=None, speed=0., slope=0., beside=None):
        """Stand on the deck, already rolling at ``speed``, on a floor that falls by ``slope`` radians.

        ``rng`` varies the robot, the board and how the duck was put on it. With ``beside``
        the duck stands on the floor instead, that many metres behind the middle of the board.
        """
        model, data = self.model, self.data
        model.opt.gravity[:] = 9.81 * math.sin(slope), 0., -9.81 * math.cos(slope)
        for name, value in self.nominal.items():
            getattr(model, name)[:] = value
        self.lag, self.motor.model.actuator.vin = 4, VOLTAGE
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        joints = self.home.copy() if pose is None else np.array(pose, float)
        offset, turn, lean = np.zeros(2), 0., np.zeros(2)
        if rng is not None:
            self.lag = int(rng.integers(3, 7))
            self.motor.model.actuator.vin = float(rng.uniform(7.2, 8.2))
            robot = np.array([model.body_rootid[b] == self.trunk for b in range(model.nbody)])
            model.body_mass[robot] *= rng.uniform(.95, 1.08)
            model.body_ipos[self.trunk, 0] += rng.uniform(-.003, .003)
            model.geom_friction[:, 0] *= rng.uniform(.7, 1.1)
            model.jnt_stiffness[self.trucks] *= rng.uniform(.6, 1.6)
            model.dof_frictionloss[self.wheels] *= rng.uniform(.4, 2.)
            joints += rng.normal(0., .02, 14)
            offset, turn, lean = rng.normal(0., .003, 2), rng.normal(0., .03), rng.normal(0., .015, 2)
        mujoco.mj_setConst(model, data)
        data.qpos[self.q] = joints
        yaw = -math.pi / 2 + turn
        quat, tilt = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, np.array([0., 0., 1.]), yaw)
        mujoco.mju_euler2Quat(tilt, np.array([*lean, 0.]), "xyz")
        result = np.zeros(4)
        mujoco.mju_mulQuat(result, quat, tilt)
        data.qpos[:3] = 0., 0., self.height + DECK_TOP + .05
        data.qpos[3:7] = result
        mujoco.mj_kinematics(model, data)
        # Centre the soles on the deck, give or take ``offset``.
        soles = [self._sole(geom) for geom in self.feet]
        middle = np.mean([s.mean(0) for s in soles], axis=0)
        data.qpos[1] -= middle[1] - offset[1]
        data.qpos[0] -= middle[0] - offset[0]
        data.qpos[2] -= min(s[:, 2].min() for s in soles) - DECK_TOP - .0005
        if beside is not None:
            data.qpos[1] = beside + (rng.uniform(-.01, .01) if rng is not None else 0.)
            data.qpos[0] = rng.uniform(-.01, .01) if rng is not None else 0.
            data.qpos[2] -= DECK_TOP
        data.qvel[0] = data.qvel[self.board_v] = speed
        data.qvel[self.wheels] = speed / WHEEL_RADIUS
        mujoco.mj_forward(model, data)
        self.motor.reset(data.qpos)
        self.targets = joints.copy()
        self.queue = [joints.copy()] * self.lag

    def _sole(self, geom):
        mesh = self.model.geom_dataid[geom]
        start = self.model.mesh_vertadr[mesh]
        points = self.model.mesh_vert[start:start + self.model.mesh_vertnum[mesh]]
        world = points @ self.data.geom_xmat[geom].reshape(3, 3).T + self.data.geom_xpos[geom]
        return world[world[:, 2] < world[:, 2].min() + .001]

    def step(self, targets):
        """Hold ``targets`` (radians, in JOINTS order) for one 20 ms control period."""
        targets = np.clip(targets, self.range[:, 0], self.range[:, 1])
        for _ in range(SUBSTEPS):
            self.queue.append(targets)
            self.motor.q_target[:] = self.queue.pop(0)
            self.motor.update()
            mujoco.mj_step(self.model, self.data)

    # What the robot can measure.
    def gravity(self):
        down = self.model.opt.gravity / np.linalg.norm(self.model.opt.gravity)
        return self.data.xmat[self.trunk].reshape(3, 3).T @ down

    def gyro(self):
        return self.data.qvel[3:6].copy()

    # What only the simulator knows.
    def board_pose(self):
        x, y = self.data.xpos[self.board][:2]
        rotation = self.data.xmat[self.board].reshape(3, 3)
        return float(x), float(y), math.atan2(rotation[1, 0], rotation[0, 0])

    def board_speed(self):
        return float(self.data.qvel[self.board_v:self.board_v + 3] @ self.data.xmat[self.board].reshape(3, 3)[:, 0])

    def touching_floor(self):
        """Names of the robot parts that touch the floor."""
        pairs = self.data.contact.geom[:self.data.ncon]
        touching = set(pairs[(pairs == self.floor).any(axis=1)].ravel().tolist()) & self.robot_geoms
        return {self.model.geom(geom).name for geom in touching}

    def riding(self):
        """Upright over the board, and nothing touches the floor."""
        away = self.data.xpos[self.trunk][:2] - self.data.xpos[self.board][:2]
        return (self.gravity()[2] < -.6 and np.linalg.norm(away) < .11
                and not self.touching_floor())
