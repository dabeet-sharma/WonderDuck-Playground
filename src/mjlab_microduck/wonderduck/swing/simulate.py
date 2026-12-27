"""CPU simulation of the WonderDuck on its swing, with the fitted servos."""

from bam.mujoco import MujocoController
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from ..cpu_actuator import load_wonderduck_model
from ..robot.resources import SCENE_XML
from .model import ANCHOR_HEIGHT, CORDS, add_swing, seated_joint_positions

CONTROL_DT, SUBSTEPS, PHYSICS_DT = 0.02, 4, 0.005
VOLTAGE, FIRMWARE_KP = 7.7, 15.0
LOSS_RANGE = (0.01, 0.05)  # N per m/s. Alone, a swing would fade to a third in 35 to 170 s.
# The robot's software smooths every target and the gyro. Share of the newest value.
TARGET_SMOOTHING = {"head": 0.5, "legs": 0.7}
GYRO_SMOOTHING = 1 - 0.5 ** (PHYSICS_DT / 0.01)
JOINTS = tuple(seated_joint_positions())
SEATED_POSE = np.array(list(seated_joint_positions().values()))
_NEWEST = np.array([TARGET_SMOOTHING["head" if name.startswith(("head", "neck")) else "legs"]
                    for name in JOINTS])


def build_swing_spec(scene=SCENE_XML, *, display=False):
    """Return the scene. Detailed meshes are kept only for ``display``; they need 3 GB."""
    spec = add_swing(mujoco.MjSpec.from_file(str(scene)))
    if not display:
        for geom in list(spec.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH and not (geom.contype or geom.conaffinity):
                spec.delete(geom)
        used = {geom.meshname for geom in spec.geoms}
        for mesh in list(spec.meshes):
            if mesh.name not in used:
                spec.delete(mesh)
        _keep_only_hulls(spec)
    return spec


def _keep_only_hulls(spec):
    """Drop mesh points inside each convex hull. MuJoCo collides hulls only, so
    contacts stay the same while a physics step gets many times faster."""
    model = spec.compile()
    for mesh in list(spec.meshes):
        index = model.mesh(mesh.name).id
        start = model.mesh_vertadr[index]
        points = model.mesh_vert[start:start + model.mesh_vertnum[index]]
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.mesh_quat[index])
        points = points @ turn.reshape(3, 3).T + model.mesh_pos[index]
        spec.add_mesh(name=f"{mesh.name}_hull", uservert=points[ConvexHull(points).vertices].ravel())
        for geom in spec.geoms:
            if geom.meshname == mesh.name:
                geom.meshname = f"{mesh.name}_hull"
        spec.delete(mesh)


class SwingSimulation:
    """One robot, reset to another random robot by each ``restart``."""

    def __init__(self):
        spec = build_swing_spec()
        spec.option.timestep = PHYSICS_DT
        motor = load_wonderduck_model(FIRMWARE_KP, VOLTAGE, None)
        for actuator in spec.actuators:
            actuator.set_to_motor()
            actuator.forcelimited, actuator.ctrllimited = True, False
            actuator.forcerange = (-1, 1)  # Set from the battery voltage in restart().
            actuator.gear = [1.0, 0, 0, 0, 0, 0]
        for joint in spec.joints:
            if joint.name in JOINTS:
                joint.damping, joint.frictionloss = np.zeros((3, 1)), 0.0
                joint.solref_friction = (-5.0e4, -2.0e2)
                joint.solimp_friction = (0.99, 0.9999, 0.001, 0.5, 2.0)
        self.model = model = spec.compile()
        self.data = mujoco.MjData(model)
        self.motor = MujocoController(motor, list(JOINTS), model, self.data)
        self.q = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        self.v = np.array([model.joint(name).dofadr[0] for name in JOINTS])
        self.limits = np.array([model.joint(name).range for name in JOINTS])
        self.anchors = [model.site(f"swing_anchor_{side}").id for side in ("left", "right")]
        self.ties = [model.site(f"{name}_tie").id for name in CORDS]
        self.root = model.body("trunk_base").id
        self.robot_mass = model.body_mass.copy()

    def restart(self, seed=0, *, randomize=True, start_angle=0.0, pose=SEATED_POSE):
        """Hang still, or be let go from ``start_angle`` radians in front of the lowest point."""
        model, data = self.model, self.data
        rng = self.rng = np.random.default_rng(seed)
        actuator = self.motor.model.actuator
        actuator.vin, actuator.kp = VOLTAGE, np.full(14, FIRMWARE_KP)
        model.body_mass[:] = self.robot_mass
        # Energy lost in the cords, knots and air. A guess until it is measured.
        model.dof_damping[:3] = 0.03
        self.lag, self.gyro_bias, self.gyro_noise = 4, np.zeros(3), 0.0
        start = np.array(pose, dtype=float)
        if randomize:
            actuator.vin = rng.uniform(7.0, 8.3)
            # One softness for the whole robot, and a little for each servo.
            actuator.kp = FIRMWARE_KP * rng.uniform(0.8, 1.1) * rng.uniform(0.95, 1.05, 14)
            model.body_mass[:] *= rng.uniform(0.95, 1.05, model.nbody)
            model.dof_damping[:3] = rng.uniform(*LOSS_RANGE)
            self.lag = int(rng.integers(3, 7))
            self.gyro_bias, self.gyro_noise = rng.normal(0, 0.01, 3), 0.03
            start += rng.normal(0, 0.01, 14)
        torque = actuator.vin * self.motor.model.kt.value / self.motor.model.R.value
        model.actuator_forcerange[:] = -torque, torque
        mujoco.mj_setConst(model, data)
        mujoco.mj_resetData(model, data)
        data.qpos[self.q] = start
        turn = np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 1.0, 0.0]), -start_angle)
        offset = data.qpos[:3] - [0.0, 0.0, ANCHOR_HEIGHT]
        mujoco.mju_rotVecQuat(data.qpos[:3], offset, turn)
        data.qpos[2] += ANCHOR_HEIGHT
        data.qpos[3:7] = turn
        mujoco.mj_forward(model, data)
        self.motor.last_ts = 0.0
        self.motor._prev_motor_torque[:] = 0.0
        actuator.q_target_smooth = None
        self.targets = start.copy()
        self.pending = [start.copy()] * self.lag
        self.smooth_gyro = np.zeros(3)

    def gyro(self):
        return self.smooth_gyro + self.gyro_bias + self.gyro_noise * self.rng.normal(size=3)

    def step(self, targets):
        """Advance one 50 Hz control step toward the 14 joint targets."""
        self.targets = _NEWEST * targets + (1 - _NEWEST) * self.targets
        for _ in range(SUBSTEPS):
            self.pending.append(self.targets)
            self.motor.q_target[:] = self.pending.pop(0)
            self.motor.update()
            mujoco.mj_step(self.model, self.data)
            self.smooth_gyro = self.smooth_gyro + GYRO_SMOOTHING * (self.data.qvel[3:6] - self.smooth_gyro)

    def measure(self):
        """Swing angle (forward positive), lean of the seat against the cords,
        sideways offset, twist and cord lengths."""
        ties = self.data.site_xpos[self.ties].reshape(2, 2, 3)  # Front and back, left and right.
        rope = ties.mean((0, 1)) - self.data.site_xpos[self.anchors].mean(0)
        span = ties[:, 0].mean(0) - ties[:, 1].mean(0)
        angle = np.arctan2(rope[0], -rope[2])
        forward = self.data.xmat[self.root].reshape(3, 3)[:, 0]
        lean = np.arctan2(forward[2], forward[0]) - angle
        return dict(angle=angle, lean=np.arctan2(np.sin(lean), np.cos(lean)), sideways=rope[1],
                    twist=np.arccos(np.clip(span[1] / np.linalg.norm(span), -1, 1)),
                    shortest=self.data.ten_length.min(), longest=self.data.ten_length.max())

    def touching(self):
        """Contacts between parts that should stay apart, deeper than 0.5 mm."""
        contact = self.data.contact
        return int((contact.dist[:self.data.ncon] < -0.0005).sum())
