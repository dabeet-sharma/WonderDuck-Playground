"""One or more WonderDucks on skates in CPU MuJoCo, with the measured servo model."""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from ..actuator.servo_controller import ServoController
from ..cpu_actuator import load_wonderduck_model
from ..robot.resources import BAM_DEFAULT_KP_FW, ROBOT_XML, home_joint_positions
from ..robot.wonderduck_contact import add_full_contacts, add_walk_contacts
from .gait import JOINTS
from .skates import SkateCfg, add_skates, wheel_names

# Friction torque of a wheel in Nm. At this weight it is a rolling resistance of 0.4 to 2.6%,
# meant to cover hard smooth floors. Carpet is far worse.
WHEEL_DRAG = (1e-4, 6e-4)
PHYSICS_DT, CONTROL_DT = .005, .02
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)


@dataclass
class Conditions:
    """What differs from one floor, robot and battery to the next."""
    wheel_drag: float = 3e-4      # Friction torque of each wheel, in Nm.
    grip: float = .9
    delay_steps: int = 4          # Command delay in 5 ms physics steps.
    battery: float = 7.7
    trunk_mass_scale: float = 1.
    gyro_noise: float = .03
    gravity_noise: float = .01
    imu_tilt: tuple = (0., 0.)    # Mounting error, in radians.

    @classmethod
    def random(cls, rng):
        return cls(wheel_drag=float(rng.uniform(*WHEEL_DRAG)), grip=float(rng.uniform(.6, 1.1)),
                   delay_steps=int(rng.integers(3, 7)), battery=float(rng.uniform(7., 8.2)),
                   trunk_mass_scale=float(rng.uniform(.95, 1.05)),
                   imu_tilt=tuple(rng.normal(0, .015, 2)))


def _robot_xml(visual):
    """The robot file. Only videos need its coloured meshes."""
    root = ET.parse(ROBOT_XML).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((ROBOT_XML.parent / compiler.get("meshdir")).resolve()))
    if not visual:
        for body in root.iter("body"):
            for geom in [geom for geom in body.findall("geom") if geom.get("group") in ("2", "5")]:
                body.remove(geom)
        used = {geom.get("mesh") for geom in root.iter("geom")}
        # The contact profiles swap in these.
        spare = re.compile("|".join(("foot_plate", "foot_upper", "hip_support", "shin_support")))
        for asset in root.iter("asset"):
            for mesh in asset.findall("mesh"):
                name = mesh.get("name") or Path(mesh.get("file")).stem
                if name not in used and not spare.search(name):
                    asset.remove(mesh)
    return ET.tostring(root, encoding="unicode")


def _read_mesh(path):
    """Points and triangles of an STL or OBJ file."""
    data = Path(path).read_bytes()
    if path.lower().endswith(".stl"):
        count = int.from_bytes(data[80:84], "little")
        rows = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                             count, 84)
        return rows["v"].reshape(-1, 3), np.arange(3 * count).reshape(-1, 3)
    points, faces = [], []
    for line in data.splitlines():
        if line.startswith(b"v "):
            points.append(line.split()[1:4])
        elif line.startswith(b"f "):
            corners = [int(corner.split(b"/")[0]) - 1 for corner in line.split()[1:]]
            faces += [(corners[0], *corners[i:i + 2]) for i in range(1, len(corners) - 1)]
    return np.array(points, dtype=float), np.array(faces)


def _coarse(path, detail):
    """The mesh with points closer than ``detail`` merged: quicker to draw, and looks the same."""
    points, faces = _read_mesh(path)
    _, number = np.unique(np.round(points / detail).astype(np.int64), axis=0, return_inverse=True)
    number = number.reshape(-1)
    merged = np.stack([np.bincount(number, points[:, axis]) for axis in range(3)], 1)
    merged /= np.bincount(number)[:, None]
    faces = number[faces]
    a, b, c = faces.T
    faces = faces[(a != b) & (b != c) & (c != a)]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return merged, faces[first]


@lru_cache(maxsize=None)
def _hull(path):
    """Corner points and faces of the convex hull, which is all that MuJoCo collides with."""
    points, _ = _read_mesh(path)
    hull = ConvexHull(np.unique(points, axis=0))
    corners = hull.points[hull.vertices]
    number = np.full(len(hull.points), -1)
    number[hull.vertices] = np.arange(len(corners))
    faces = number[hull.simplices]
    # Turn every triangle to face outwards.
    a, b, c = (corners[faces[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, ::-1]
    return corners, faces


def duck_spec(skates=SkateCfg(), *, visual=False, full_contacts=True):
    spec = mujoco.MjSpec.from_string(_robot_xml(visual))
    for mesh in spec.meshes:
        path = str(Path(spec.meshdir) / mesh.file)
        corners, faces = _coarse(path, .0005 / abs(mesh.scale[0])) if visual else _hull(path)
        mesh.file = ""
        mesh.uservert, mesh.userface = corners.ravel(), faces.ravel()
    (add_full_contacts if full_contacts else add_walk_contacts)(spec)
    return add_skates(spec, skates)


def build_world(ducks=1, *, skates=SkateCfg(), motor=None, visual=False, full_contacts=True,
                customize=None):
    spec = mujoco.MjSpec()
    # The robot file's own solver settings, so that attaching it changes nothing.
    robot = mujoco.MjSpec.from_string(_robot_xml(visual=False)).option
    for name in ("integrator", "cone", "solver", "iterations", "ls_iterations", "impratio"):
        setattr(spec.option, name, getattr(robot, name))
    spec.option.timestep = PHYSICS_DT
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, .1),
                            friction=(1., .005, .0001))
    for index in range(ducks):
        spec.attach(duck_spec(skates, visual=visual, full_contacts=full_contacts), prefix=f"duck{index}_",
                    frame=spec.worldbody.add_frame())
    if motor is not None:
        limit = motor.actuator.vin * motor.kt.value / motor.R.value
        for actuator in spec.actuators:
            joint = spec.joint(actuator.target)
            actuator.set_to_motor()
            actuator.forcelimited = True
            actuator.forcerange = (-limit, limit)
            actuator.ctrllimited = False
            actuator.gear = [1., 0., 0., 0., 0., 0.]
            joint.damping = np.zeros((3, 1))
            joint.frictionloss = 0.
            joint.solref_friction = (-5.e4, -2.e2)
            joint.solimp_friction = (.99, .9999, .001, .5, 2.)
    if customize:
        customize(spec)
    return spec


class Rink:
    def __init__(self, ducks=1, *, skates=SkateCfg(), full_contacts=True, customize=None):
        self.ducks, self.skates = ducks, skates
        self.motor = load_wonderduck_model(BAM_DEFAULT_KP_FW, 7.7, None)
        self.model = build_world(ducks, skates=skates, motor=self.motor,
                                 full_contacts=full_contacts, customize=customize).compile()
        self.data = mujoco.MjData(self.model)
        model, prefixes = self.model, [f"duck{index}_" for index in range(ducks)]
        joints = [model.joint(prefix + name).id for prefix in prefixes for name in JOINTS]
        actuators = {int(model.actuator_trnid[i, 0]): model.actuator(i).name for i in range(model.nu)}
        self.servos = ServoController(self.motor, [actuators[joint] for joint in joints],
                                      model, self.data, vin_drop_gain=None, vin_min=None)
        self.joint_q = model.jnt_qposadr[joints]
        self.joint_limits = model.jnt_range[joints].T
        self.home = np.tile([home_joint_positions()[name] for name in JOINTS], ducks)
        self.trunks = [model.body(prefix + "trunk_base").id for prefix in prefixes]
        roots = [model.joint(prefix + "root_freejoint").id for prefix in prefixes]
        self.root_q, self.root_v = model.jnt_qposadr[roots], model.jnt_dofadr[roots]
        wheels = [wheel_names(prefix) for prefix in prefixes]
        self.wheel_dofs = np.array([[int(model.joint(n).dofadr[0]) for n in names] for names in wheels])
        self.wheel_geoms = np.array([[model.geom(f"{p}{s}_{w}_wheel_collision").id
                                      for s in ("left", "right") for w in ("front", "rear")]
                                     for p in prefixes])
        self.trunk_mass = model.body_mass[self.trunks].copy()
        self.trunk_inertia = model.body_inertia[self.trunks].copy()
        self.duck_of_body = np.full(model.nbody, -1)
        for body in range(1, model.nbody):
            name = model.body(body).name
            if name.startswith("duck"):
                self.duck_of_body[body] = int(name[4:name.index("_")])
        self.stance_height = .111848115018488 + skates.sole_height

    def reset(self, poses, conditions=None, rng=None):
        """``poses`` holds x, y and yaw of each duck; ``conditions`` one entry per duck."""
        model, data = self.model, self.data
        self.conditions = conditions or [Conditions() for _ in range(self.ducks)]
        self.rng = rng or np.random.default_rng(0)
        for index, condition in enumerate(self.conditions):
            model.dof_frictionloss[self.wheel_dofs[index]] = condition.wheel_drag
            model.geom_friction[self.wheel_geoms[index], 0] = condition.grip
            model.body_mass[self.trunks[index]] = self.trunk_mass[index] * condition.trunk_mass_scale
            model.body_inertia[self.trunks[index]] = (self.trunk_inertia[index]
                                                      * condition.trunk_mass_scale)
        mujoco.mj_setConst(model, mujoco.MjData(model))
        mujoco.mj_resetData(model, data)
        for index, (x, y, yaw) in enumerate(poses):
            start = self.root_q[index]
            data.qpos[start:start + 7] = (x, y, self.stance_height, math.cos(yaw / 2), 0, 0,
                                          math.sin(yaw / 2))
        data.qpos[self.joint_q] = self.home
        self.servos.reset(data.qpos)
        self.motor.actuator.vin = np.repeat([c.battery for c in self.conditions], 14)
        longest = max(c.delay_steps for c in self.conditions)
        self.history = np.tile(self.home, (longest + 1, 1))
        self.delays = np.repeat([c.delay_steps for c in self.conditions], 14)
        self.columns = np.arange(14 * self.ducks)
        mujoco.mj_forward(model, data)

    def senses(self, index):
        """Gyro and gravity direction in the trunk frame, and joint angles, as measured."""
        condition = self.conditions[index]
        dof = self.root_v[index]
        gyro = self.data.qvel[dof + 3:dof + 6] + self.rng.normal(0, condition.gyro_noise, 3)
        gravity = -self.data.xmat[self.trunks[index]].reshape(3, 3)[2]
        gravity = gravity + self.rng.normal(0, condition.gravity_noise, 3)
        pitch, roll = condition.imu_tilt
        joints = self.data.qpos[self.joint_q[14 * index:14 * index + 14]]
        return gyro, gravity + (pitch, roll, 0.), joints + self.rng.normal(0, .002, 14)

    def step(self, targets):
        """One 20 ms control period with 14 joint targets per duck."""
        targets = np.clip(np.reshape(targets, -1), *self.joint_limits)
        for _ in range(SUBSTEPS):
            self.history = np.roll(self.history, 1, axis=0)
            self.history[0] = targets
            self.servos.q_target[:] = self.history[self.delays, self.columns]
            self.servos.update()
            mujoco.mj_step(self.model, self.data)

    def pose(self, index):
        rotation = self.data.xmat[self.trunks[index]].reshape(3, 3)
        start = self.root_q[index]
        return np.array([*self.data.qpos[start:start + 2], math.atan2(rotation[1, 0], rotation[0, 0])])

    def velocity(self, index):
        """Forward and sideways speed over the floor, in the duck's heading frame."""
        yaw, dof = self.pose(index)[2], self.root_v[index]
        vx, vy = self.data.qvel[dof:dof + 2]
        return np.array([math.cos(yaw) * vx + math.sin(yaw) * vy,
                         -math.sin(yaw) * vx + math.cos(yaw) * vy])

    def touching(self):
        """Pairs of ducks that are in contact."""
        geoms = self.data.contact.geom[:self.data.ncon]
        ducks = self.duck_of_body[self.model.geom_bodyid[geoms]]
        return {(int(min(a, b)), int(max(a, b))) for a, b in ducks if a != b and min(a, b) >= 0}

    def upright(self, index):
        return float(self.data.xmat[self.trunks[index]].reshape(3, 3)[2, 2])

    def fallen(self, index):
        return self.upright(index) < .6 or self.data.xpos[self.trunks[index], 2] < .07
