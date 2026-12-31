"""Step many WonderDucks at once on an ordinary processor.

``fastsim.c`` is compiled on first use, so a C compiler with OpenMP is needed
(``gcc``; on Windows, use WSL). Robot, contacts and servos are the ones that
``infer_velocity.py`` replays policies with.
"""

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco
import numpy as np

from ..infer_velocity import CONTROL_DT, PHYSICS_DT, build_model, parse_args
from ..swing.simulate import _keep_only_hulls

SOURCE = Path(__file__).with_name("fastsim.c")
WALKING = Path(__file__).resolve().parents[1] / "teachers/walking.onnx"
SERVO_FIELDS = (
    "kt", "R", "gain", "max_velocity", "deadband_rad", "friction_base", "friction_stribeck",
    "load_friction_motor", "load_friction_external", "load_friction_motor_stribeck",
    "load_friction_external_stribeck", "load_friction_motor_quad", "load_friction_external_quad",
    "dtheta_stribeck", "alpha", "friction_viscous")
PARAMETERS = ("lag", "volts", "joint_friction", "foot_friction", "trunk_mass",
              "trunk_x", "trunk_y", "trunk_z", "head_x", "head_y", "head_z")


def _library():
    package = Path(mujoco.__file__).parent
    shared = next(package.glob("libmujoco.so*"), None) or next(package.glob("libmujoco*.dylib"))
    key = hashlib.sha256(SOURCE.read_bytes() + mujoco.__version__.encode()).hexdigest()[:16]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wonderduck"
    target = cache / f"fastsim-{key}.so"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            output = Path(folder) / target.name
            subprocess.run([
                os.environ.get("CC", "gcc"), "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
                str(SOURCE), f"-I{package / 'include'}", str(shared), f"-Wl,-rpath,{package}",
                "-lm", "-o", str(output)], check=True)
            output.replace(target)
    return ctypes.CDLL(str(target))


def lighten(spec):
    """Drop display meshes and cut collision meshes to their hulls. Contacts stay the same."""
    for geom in list(spec.geoms):
        if (geom.type == mujoco.mjtGeom.mjGEOM_MESH and not (geom.contype or geom.conaffinity)
                and not geom.name.endswith("_collision")):
            spec.delete(geom)
    used = {geom.meshname for geom in spec.geoms}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
    _keep_only_hulls(spec)


def light_model(profile="walk", change=None):
    """The model that infer_velocity.py replays policies with, made light. ``change`` can edit it further."""
    def customize(spec):
        lighten(spec)
        if change:
            change(spec)
        spec.memory = 2**20  # Room for contacts, per robot.

    args = parse_args(["velocity", str(WALKING), "--collision-profile", profile, "--kp-fw", "15"], replay=True)
    args.customize_scene = customize
    model, _, controller = build_model(args, None, None)
    return model, controller


def _pointer(array, kind=ctypes.c_double):
    return array.ctypes.data_as(ctypes.POINTER(kind))


class RobotPool:
    """``count`` robots. Joints are in the policy's order everywhere in Python.

    ``change`` can edit each robot's scene, such as put more things in it. Then ``feet`` and
    ``sites`` can name other parts whose floor contact is measured.
    """

    def __init__(self, count, profile="walk", change=None, *,
                 feet=("left_foot_collision", "right_foot_collision"), sites=("left_foot", "right_foot")):
        self.library = library = _library()
        self.model, controller = light_model(profile, change)
        model, motor = self.model, controller.model
        joints = model.actuator_trnid[:, 0].astype(np.int32)
        self.to_policy = np.argsort(joints)  # policy joint -> actuator
        self.to_actuator = np.argsort(self.to_policy)
        names = [model.joint(int(joint)).name for joint in joints[self.to_policy]]
        self.joint_names = tuple(names)
        home = model.key("home")
        self.home_qpos = home.qpos.copy()
        self.home = home.qpos[7:21].copy()
        self.limits = model.jnt_range[np.sort(joints)].copy()
        actuator = motor.actuator
        values = {name: getattr(motor, name).value for name in SERVO_FIELDS if name != "gain"}
        values["gain"] = actuator.error_gain * motor.error_gain_ratio.value * actuator.kp
        servo = np.array([values[name] for name in SERVO_FIELDS])
        feet = np.array([model.geom(name).id for name in feet], np.int32)
        sites = np.array([model.site(name).id for name in sites], np.int32)
        self.count = count
        self.qpos = np.tile(self.home_qpos, (count, 1))
        self.qvel = np.zeros((count, model.nv))
        self.extra = np.zeros((count, 15))
        self.head_body = model.body("head_roll").id
        integer = ctypes.c_int
        library.pool_new.restype = ctypes.c_void_p
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "robot.mjb"
            mujoco.mj_saveModel(model, str(path), None)
            self.pool = ctypes.c_void_p(library.pool_new(
                str(path).encode(), count, round(CONTROL_DT / PHYSICS_DT), _pointer(servo),
                _pointer(joints, integer), _pointer(feet, integer), _pointer(sites, integer),
                model.body("trunk_base").id))
        if not self.pool:
            raise RuntimeError("The robot model could not be loaded")

    def reset(self, ids, qpos, qvel, parameters, targets=None):
        """Restart robots ``ids``; ``parameters`` has one column per entry of PARAMETERS.

        For a robot that is already moving, ``targets`` is what its joints were last asked for.
        """
        ids = np.ascontiguousarray(ids, np.int32)
        qpos, qvel, parameters = (np.ascontiguousarray(a, np.float64) for a in (qpos, qvel, parameters))
        assert qpos.shape == (len(ids), self.model.nq) and qvel.shape == (len(ids), self.model.nv)
        assert parameters.shape == (len(ids), len(PARAMETERS))
        if targets is not None:
            targets = np.ascontiguousarray(targets[:, self.to_actuator], np.float64)
        self.qpos[ids], self.qvel[ids] = qpos, qvel
        self.library.pool_reset(self.pool, _pointer(ids, ctypes.c_int), len(ids), _pointer(qpos),
                                _pointer(qvel), _pointer(parameters), self.head_body,
                                None if targets is None else _pointer(targets))

    def set_gaps(self, gaps):
        """Near and far edge of every robot's gap, along x. Touches in it show up in ``extra[:, 9]``."""
        gaps = np.ascontiguousarray(gaps, np.float64)
        assert gaps.shape == (self.count, 2)
        self.library.pool_gaps(self.pool, _pointer(gaps))

    def set_box(self, ids, geom, sizes):
        """Give the box ``geom`` of robots ``ids`` other half sizes, one row for each robot."""
        ids, sizes = np.ascontiguousarray(ids, np.int32), np.ascontiguousarray(sizes, np.float64)
        assert sizes.shape == (len(ids), 3)
        self.library.pool_box(self.pool, _pointer(ids, ctypes.c_int), len(ids), self.model.geom(geom).id,
                              _pointer(sizes))

    def watch_below(self, geom):
        """Report how hard anything presses on ``geom``, such as the floor under a beam, in ``extra[:, 12]``."""
        self.library.pool_below(self.pool, self.model.geom(geom).id)

    def set_body_friction(self, ids, friction):
        """Set the floor grip of the head, trunk and legs of robots ``ids``; it is 1 otherwise."""
        ids, friction = np.ascontiguousarray(ids, np.int32), np.ascontiguousarray(friction, np.float64)
        assert friction.shape == (len(ids),)
        self.library.pool_body_friction(self.pool, _pointer(ids, ctypes.c_int), len(ids), _pointer(friction))

    def set_geom_friction(self, ids, geoms, friction):
        """Set the grip of the parts named in ``geoms`` on robots ``ids``, one value for each robot."""
        ids, friction = np.ascontiguousarray(ids, np.int32), np.ascontiguousarray(friction, np.float64)
        geoms = np.array([self.model.geom(name).id for name in geoms], np.int32)
        assert friction.shape == (len(ids),)
        self.library.pool_geom_friction(self.pool, _pointer(ids, ctypes.c_int), len(ids),
                                        _pointer(geoms, ctypes.c_int), len(geoms), _pointer(friction))

    def set_loose(self, body):
        """Leave the floor's force on a loose object, such as a ball, out of ``extra``."""
        self.library.pool_loose(self.pool, self.model.body(body).id)

    def set_spring(self, ids, joint, stiffness, damping, friction):
        """Give the spring joint of robots ``ids`` other properties, one value for each robot."""
        ids = np.ascontiguousarray(ids, np.int32)
        values = np.ascontiguousarray(np.column_stack([stiffness, damping, friction]), np.float64)
        assert values.shape == (len(ids), 3)
        self.library.pool_spring(self.pool, _pointer(ids, ctypes.c_int), len(ids),
                                 self.model.joint(joint).id, _pointer(values))

    def set_rope(self, ids, geom, values, reach=.03):
        """Turn a rope about a level axis across the path of robots ``ids``. It touches nothing.

        ``geom`` names a capsule along y in the world. ``values`` has a row for each robot: on,
        axis x, axis y, axis height, radius, angle (0 at the bottom, where it moves towards -x)
        and speed in rad/s. ``read_rope`` tells how near it came, up to ``reach``.
        """
        ids, values = np.ascontiguousarray(ids, np.int32), np.ascontiguousarray(values, np.float64)
        assert values.shape == (len(ids), 7)
        self.library.pool_rope(self.pool, _pointer(ids, ctypes.c_int), len(ids), self.model.geom(geom).id,
                               ctypes.c_double(reach), _pointer(values))

    def read_rope(self):
        """Smallest distance between rope and robot in the last step, and the rope's angle now."""
        out = np.zeros((self.count, 2))
        self.library.pool_rope_read(self.pool, _pointer(out))
        return out[:, 0], out[:, 1]

    def tops(self):
        """Height of the highest point of every robot, as of the last ``step`` or ``reset``."""
        tops = np.zeros(self.count)
        self.library.pool_tops(self.pool, _pointer(tops))
        return tops

    def step(self, targets):
        """Advance one 20 ms policy step towards joint ``targets``; edits to qpos and qvel count."""
        targets = np.ascontiguousarray(targets[:, self.to_actuator], np.float64)
        self.library.pool_step(self.pool, _pointer(targets), _pointer(self.qpos),
                               _pointer(self.qvel), _pointer(self.extra))

    def __del__(self):
        if getattr(self, "pool", None):
            self.library.pool_free(self.pool)
            self.pool = None
