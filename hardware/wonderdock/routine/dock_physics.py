"""The WonderDuck, its charging tail and the dock in MuJoCo, driven by the robot's released policies.

Dock frame used everywhere in this folder: metres, origin on the floor below the docked duck's trunk, x pointing out of
the dock into the room, y to the docked duck's left, z up. A docked duck is at (0, 0) with heading 0. In the dock's CAD
frame that is x = -Y - 59.1 mm and y = X.
"""

import math
from pathlib import Path

import mujoco
import numpy as np

from mjlab_microduck.wonderduck import infer_velocity
from mjlab_microduck.wonderduck.fitted_control import policy_calibration

WALK = Path(infer_velocity.__file__).parent / "teachers/walking.onnx"
CAD_BACK = .0591            # trunk origin to the back of the battery cover
SEAT_Z = .0627              # trunk height the dock was drawn for
SPRING_K = 108.             # N/m sideways, computed for the 0.2 mm strip as drawn (3EI/L^3 on a 34 mm slanted cantilever)


def cad(x, y, z):
    """CAD millimetres to dock-frame metres."""
    return (-y / 1000 - CAD_BACK, x / 1000, z / 1000)


def prism(polygon, z0, z1, top=None):
    """Convex prism from a CAD polygon. `top` gives another outline at the top."""
    return [cad(x, y, z0) for x, y in polygon] + [cad(x, y, z1) for x, y in (top or polygon)]


def dock_solids():
    """The dock's convex pieces, as drawn in ../source."""
    h, c, lead, slope_z, lean_z, top = 15., 24., 22., 70., 62., 88.   # half throat, cheek, slope and its heights
    solids = {
        "foot": prism([(-52, 8), (52, 8), (52, 128), (-52, 128)], 0, 4),
        "bay": prism([(-36, 75), (36, 75), (36, 120), (-36, 120)], 0, 46.4),
        "sign_neck": prism([(-25, 120.4), (25, 120.4), (25, 125.4), (-25, 125.4)], 6, 140),
        "sign_head": [cad(47 * math.cos(a), y, 179 + 47 * math.sin(a))
                      for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for y in (120.4, 125.4)],
        "rear": prism([(-c, 70), (c, 70), (c, 75), (-c, 75)], 4, lean_z),
        "rear_lean": prism([(-c, 70), (c, 70), (c, 75), (-c, 75)], lean_z, top,
                           [(-c - 16, 70), (c + 16, 70), (c + 16, 75), (-c - 16, 75)]),
    }
    part = (slope_z - lean_z) / (top - lean_z)      # how much of the outer lean is reached where the slope starts

    def cheek(inner, outer):
        return [(inner, 24), (inner, 75), (outer, 75), (outer, 24)]

    def flare(inner, outer_tip, outer_cheek):
        return [(inner, 24), (inner + 16, 8), (outer_tip, 8), (outer_tip, 11), (outer_cheek, 26)]

    levels = [(4., 0., 0.), (lean_z, 0., 0.), (slope_z, part, 0.), (top, 1., lead)]
    for side, s in (("left", 1), ("right", -1)):
        for i, ((z0, lean0, in0), (z1, lean1, in1)) in enumerate(zip(levels, levels[1:])):
            shapes = {"cheek": [cheek(h + n, c + 16 * k) for k, n in ((lean0, in0), (lean1, in1))],
                      "flare": [flare(h + n, 35 + 21 * k, c + 16 * k) for k, n in ((lean0, in0), (lean1, in1))]}
            for name, (low, high) in shapes.items():
                solids[f"{name}_{side}_{i}"] = prism([(s * x, y) for x, y in low], z0, z1, [(s * x, y) for x, y in high])
        solids[f"pad_{side}"] = [cad(s * x, y, z) for y in (29, 43) for x, z in ((38, 70), (50, 80), (50, top), (38, top))]
    return solids


def tail_solids():
    """The tail in the trunk's frame, seated."""
    up = np.array([0., 0., SEAT_Z])
    root = [(-13, 5.3), (13, 5.3), (13, 46.5), (-13, 46.5)]
    nose = [(-13, 46.5), (13, 46.5), (5, 66.5), (0, 68), (-5, 66.5)]
    keel_root = [(-9, 5.3), (9, 5.3), (9, 45), (-9, 45)]
    keel_nose = [(-9, 45), (9, 45), (2, 63), (0, 64), (-2, 63)]
    return {name: [np.array(p) - up for p in prism(low, 49, 53, full) + prism(full, 53, 86)]
            for name, low, full in (("root", keel_root, root), ("nose", keel_nose, nose))}


STRIP = ((12., 46.), (54.5, 81.5))      # copper strips on the tail's sides: CAD Y and Z, mm
SPRING_Y, SPRING_Z = 36., 64.           # where the springs touch, CAD mm
SPRING_REACH = 4.5                      # mm the free spring stands out of the cheek


def add_dock(spec):
    def mesh(name, points):
        spec.add_mesh(name=name, uservert=np.asarray(points, float).ravel())
    plastic = dict(type=mujoco.mjtGeom.mjGEOM_MESH, friction=(.35, .005, .0001), condim=3, priority=2)
    for name, points in dock_solids().items():
        mesh(f"dock_{name}", points)
        spec.worldbody.add_geom(name=f"dock_{name}", meshname=f"dock_{name}", rgba=(.12, .3, .55, 1), **plastic)
    trunk = spec.body("trunk_base")
    for name, points in tail_solids().items():
        mesh(f"tail_{name}", points)
        trunk.add_geom(name=f"tail_{name}", meshname=f"tail_{name}", mass=.0125, contype=3,
                       rgba=(.88, .48, .12, 1), **plastic)
    for side, s in (("left", 1), ("right", -1)):
        # A rounded sprung contact that can be pushed flat into the cheek.
        x, y, z = cad((15. - SPRING_REACH + 3.) * s, SPRING_Y, SPRING_Z)
        leaf = spec.worldbody.add_body(name=f"leaf_{side}", pos=(x, y, z))
        leaf.explicitinertial, leaf.mass, leaf.inertia = True, .02, (1e-5, 1e-5, 1e-5)
        joint = leaf.add_joint(name=f"leaf_{side}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(0, s, 0),
                               limited=True, range=(0, SPRING_REACH / 1000), damping=[1, 0, 0])
        joint.stiffness = [SPRING_K, 0, 0]
        leaf.add_geom(name=f"leaf_{side}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(.003, 0, 0), density=0,
                      friction=(.25, .005, .0001), condim=3, priority=3, contype=0, conaffinity=2, rgba=(.8, .55, .3, 1))


class Duck(infer_velocity.VelocitySimulation):
    """One WonderDuck in front of the dock. walk, sit and stand are the policies the robot ships with."""

    def __init__(self, sit_policy):
        # The sitting robot touches the ground with its body, so all of its collision shapes are on.
        args = infer_velocity.parse_args(["velocity", str(WALK), "--collision-profile", "full"], replay=True)
        args.customize_scene = add_dock
        super().__init__(args)
        self.sessions = {"walk": self.session, "sit": infer_velocity.load_session(sit_policy)}
        self.references = {}
        for name, session in self.sessions.items():
            self.adapter.validate_policy(session, name)
            self.references[name] = self.adapter.policy_reference
        self.use("walk")
        self.set_limits((.4, .3, 1.5))
        calibration = policy_calibration(WALK)
        self.delay_steps = calibration["delay_steps"]
        self.leaves = {side: (self.model.joint(f"leaf_{side}").qposadr[0], self.model.geom(f"leaf_{side}").id)
                       for side in ("left", "right")}
        self.tail_geoms = {self.model.geom(f"tail_{n}").id for n in ("root", "nose")}
        # Every shape that is part of the robot, for changing its grip on the floor.
        self.robot_geoms = [g for g in range(self.model.ngeom) if self.model.geom_contype[g]
                            and self.model.body_rootid[self.model.geom_bodyid[g]] == self.model.body_rootid[self.trunk]
                            and g not in self.tail_geoms]

    def use(self, name):
        self.policy, self.session = name, self.sessions[name]
        self.adapter.policy_reference = self.references[name]

    def task_twist(self):
        return (1., 0., 0.) if self.policy == "sit" and self.sitting else (0., 0., 0.) if self.policy == "sit" else self.velocity

    def place(self, x, y, yaw, grip=1., delay=4):
        self.adapter.lag = delay
        self.use("walk")
        self.reset()
        root = self.root_qpos
        self.data.qpos[root:root + 2] = x, y
        self.data.qpos[root + 3:root + 7] = math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)
        self.model.geom_friction[self.robot_geoms, 0] = grip
        self.model.geom_friction[self.model.geom("ground").id, 0] = grip
        mujoco.mj_forward(self.model, self.data)

    def step(self):
        """One 20 ms control period."""
        self.control_step()
        for _ in range(4):
            self.physics_step()

    @property
    def pose(self):
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        return np.array([*self.data.xpos[self.trunk][:2], math.atan2(rotation[1, 0], rotation[0, 0])])

    @property
    def tilt(self):
        return math.acos(min(1., self.data.xmat[self.trunk].reshape(3, 3)[2, 2]))

    def contacts(self):
        """Spring force in N on each contact strip, 0 where the spring isn't on the strip."""
        forces = {}
        for side, (joint, geom) in self.leaves.items():
            touching = any(geom in pair and self.tail_geoms & set(pair)
                           for pair in (c.geom for c in self.data.contact[:self.data.ncon]))
            local = self.data.xmat[self.trunk].reshape(3, 3).T @ (self.data.geom_xpos[geom] - self.data.xpos[self.trunk])
            y, z = (-local[0] - CAD_BACK) * 1000, (local[2] + SEAT_Z) * 1000
            on_strip = STRIP[0][0] < y < STRIP[0][1] and STRIP[1][0] < z < STRIP[1][1]
            forces[side] = SPRING_K * self.data.qpos[joint] if touching and on_strip else 0.
        return forces

    @property
    def connected(self):
        return min(self.contacts().values()) > .1
