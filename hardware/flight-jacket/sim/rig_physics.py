"""The flight jacket in MuJoCo: a winged rig with three fans that the WonderDuck backs into, sits in and is locked to.

The seat is the WonderDock's throat, so the duck wears the same tail for charging and for flying and gets in with the
same routine. Frame as in ../../wonderdock/routine: metres, origin on the floor below the seated duck's trunk, x out
of the seat toward the front, y to the seated duck's left, z up.

Nothing here has been built. Masses are estimates from the drawing and from shop listings.
"""

import math
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wonderdock/routine"))

import dock_physics as dock                                              # noqa: E402
from mjlab_microduck.wonderduck import infer_velocity                    # noqa: E402
from mjlab_microduck.wonderduck.fitted_control import policy_calibration  # noqa: E402

FLOOR = .0025                # thickness of the floor plate the duck stands and sits on
FLOOR_BACK, FLOOR_FRONT, FLOOR_HALF_WIDTH = -.130, .150, .085
FAN_Z = .085                 # height of the propellers
WING_FAN_Y = .200            # the two 7-inch fans, left and right of the duck
TAIL_FAN_X = -.335           # the 5-inch fan behind it, which leans sideways to turn the rig
TUBE_Z = FAN_Z - .030
FANS = np.array([[0., WING_FAN_Y, FAN_Z], [0., -WING_FAN_Y, FAN_Z], [TAIL_FAN_X, 0., FAN_Z]])
SEAT_SOLIDS = ("rear", "rear_lean", "cheek", "flare", "pad")      # the parts of the dock that make the seat

# The lock: a tapered pin slides sideways through a loop on top of the duck's tail.
SEATED_X = -.010             # where the trunk ends up when the duck has sat down, measured over random starts
PIN_X, PIN_Z = -.105, .0975
PIN_TRAVEL = .046
LOOP_HALF_HOLE, LOOP_WALL = .007, .0025
PIN_PROFILE = ((.022, .0015, .030, .003), (.030, .003, .058, .0064), (.058, .0064, .086, .0064))  # y0, r0, y1, r1
PIN_SPEED, PIN_FORCE = .075, 10.      # a 9 g servo on a rack: the whole way in 0.6 s, 10 N at most
TAIL_MASS = .028                      # tail, mount and loop on the duck

# name: (mass kg, centre, half size). Collision boxes are made from the ones in BOXES below.
BATTERY_X = -.165
PARTS = {
    "seat": (.173, (-.105, 0., .055), (.035, .025, .03)),               # seat back, pin, its servo and guide posts
    "floor": (.071, ((FLOOR_BACK + FLOOR_FRONT) / 2, 0., FLOOR / 2),
              ((FLOOR_FRONT - FLOOR_BACK) / 2, FLOOR_HALF_WIDTH, FLOOR / 2)),
    "front_strut": (.022, (0., 0., FLOOR / 2), (.012, WING_FAN_Y, FLOOR / 2)),
    "back_strut": (.012, (-.160, 0., FLOOR / 2), (.012, .10, FLOOR / 2)),
    "battery": (.174, (BATTERY_X, 0., .035), (.0165, .038, .018)),       # 4S 1500 mAh
    # flight controller 11 g, motor drivers 24 g, receiver, position sensor, Remote ID 28 g, cover 43 g, wires 40 g
    "electronics": (.189, (BATTERY_X, 0., .066), (.02, .02, .008)),
    "sign": (.014, (dock.cad(0, 133, 179)[0], 0., .15), (.0025, .056, .056)),
    "spine": (.024, ((TAIL_FAN_X - .153) / 2, 0., TUBE_Z), ((-.153 - TAIL_FAN_X) / 2, .005, .005)),
    "tail_servo": (.014, (TAIL_FAN_X + .02, 0., TUBE_Z), (.012, .006, .012)),
    "tail_leg": (.006, (TAIL_FAN_X, 0., .03), (.004, .004, .03)),
    "tail_fan": (.032 + .0045 + .0442, FANS[2], (.05, .05, .01)),        # motor, propeller, guard
}
for _side, _s in (("left", 1), ("right", -1)):
    PARTS |= {
        f"rear_arm_{_side}": (.018, (-.153, _s * .10, TUBE_Z), (.005, .10, .005)),
        f"boom_{_side}": (.022, (-.0765, _s * WING_FAN_Y, TUBE_Z), (.0765, .005, .005)),
        f"wing_{_side}": (.0745, (-.02, _s * (WING_FAN_Y + .15), FAN_Z + .055), (.09, .075, .0008)),
        f"leg_{_side}": (.005, (0., _s * (WING_FAN_Y - .006), TUBE_Z / 2), (.004, .004, TUBE_Z / 2)),
        f"wing_fan_{_side}": (.054 + .009 + .075, FANS[0 if _s > 0 else 1], (.07, .07, .01)),
    }
NO_COLLISION = ("seat", "floor", "electronics", "sign", "tail_servo", "wing_left", "wing_right",
                "tail_fan", "wing_fan_left", "wing_fan_right")
GUARD_RADIUS = {"wing_fan_left": .098, "wing_fan_right": .098, "tail_fan": .071}


def rig_mass():
    return sum(mass for mass, _, _ in PARTS.values())


def rig_inertia():
    """Mass, centre of mass and inertia about it, with every part taken as a solid box."""
    mass = rig_mass()
    centre = sum(m * np.array(c, float) for m, c, _ in PARTS.values()) / mass
    inertia = np.zeros((3, 3))
    for m, c, h in PARTS.values():
        r, h = np.array(c, float) - centre, np.array(h, float)
        inertia += m * ((r @ r) * np.eye(3) - np.outer(r, r))
        inertia += m / 3 * np.diag([h[1] ** 2 + h[2] ** 2, h[0] ** 2 + h[2] ** 2, h[0] ** 2 + h[1] ** 2])
    return mass, centre, inertia


def _cone(y0, r0, y1, r1, sides=12):
    angles = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    return [[r * math.cos(a), y, r * math.sin(a)] for y, r in ((y0, r0), (y1, r1)) for a in angles]


def add_rig(spec):
    plastic = dict(type=mujoco.mjtGeom.mjGEOM_MESH, friction=(.35, .005, .0001), condim=3, priority=2, mass=0,
                   density=0)
    rig = spec.worldbody.add_body(name="rig")
    rig.add_freejoint(name="rig_free")
    mass, centre, inertia = rig_inertia()
    rig.mass, rig.ipos, rig.explicitinertial = mass, centre, True
    rig.fullinertia = [inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]]

    # The seat: the dock's throat, standing on the floor plate.
    for name, points in dock.dock_solids().items():
        if name.startswith(SEAT_SOLIDS):
            spec.add_mesh(name=f"seat_{name}", uservert=(np.array(points) + (0, 0, FLOOR)).ravel())
            rig.add_geom(name=f"seat_{name}", meshname=f"seat_{name}", rgba=(.12, .3, .55, 1), **plastic)
    # The floor plate, with a front edge that slopes down to the ground so that the duck walks on without a step.
    b, f, w = FLOOR_BACK, FLOOR_FRONT, FLOOR_HALF_WIDTH
    plate = [[x, y, z] for y in (-w, w) for x, z in ((b, 0), (b, FLOOR), (f - .02, FLOOR), (f, .0003), (f, 0))]
    spec.add_mesh(name="floor", uservert=np.array(plate).ravel())
    floor = rig.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="floor", mass=0, density=0,
                         friction=[.9, .005, .0001], condim=3, rgba=(.85, .87, .88, 1))
    floor.contype = floor.conaffinity = 3
    for name, (_, position, half) in PARTS.items():
        if name in GUARD_RADIUS:
            geom = rig.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=position,
                                size=[GUARD_RADIUS[name], .015, 0], mass=0, density=0, rgba=(.15, .3, .75, .6))
            geom.contype = geom.conaffinity = 3
        elif name not in ("seat", "floor"):
            geom = rig.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=position, size=half, mass=0, density=0,
                                friction=[1. if "leg" in name else .9 if "strut" in name else .6, .005, .0001],
                                condim=3, rgba=(.85, .87, .88, 1))
            geom.contype = geom.conaffinity = 0 if name in NO_COLLISION else 3

    pin = rig.add_body(name="pin", pos=[PIN_X, 0, PIN_Z])
    pin.mass, pin.inertia, pin.ipos, pin.explicitinertial = .012, [2e-6] * 3, [0, 0, 0], True
    pin.add_joint(name="pin", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, -1, 0], limited=True,
                  range=[0, PIN_TRAVEL], damping=[8, 0, 0])
    for i, section in enumerate(PIN_PROFILE):
        spec.add_mesh(name=f"pin_{i}", uservert=np.array(_cone(*section)).ravel())
        geom = pin.add_geom(name=f"pin_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"pin_{i}", mass=0, density=0,
                            rgba=(.95, .55, .15, 1), friction=(.25, .005, .0001), condim=3, priority=4)
        geom.contype = geom.conaffinity = 4       # the pin touches only the loop

    trunk = spec.body("trunk_base")
    tail = trunk.add_body(name="tail_mass", pos=[-.08, 0, .01])
    tail.mass, tail.inertia, tail.ipos, tail.explicitinertial = TAIL_MASS, [1e-5] * 3, [0, 0, 0], True
    for name, points in dock.tail_solids().items():
        spec.add_mesh(name=f"tail_{name}", uservert=np.asarray(points, float).ravel())
        trunk.add_geom(name=f"tail_{name}", meshname=f"tail_{name}", contype=3, conaffinity=3,
                       rgba=(.88, .48, .12, 1), **plastic)
    # The loop: four bars round a square hole of 14 mm, standing on the tail.
    x, z = LOOP_OFFSET[0], LOOP_OFFSET[2]
    h, e = LOOP_HALF_HOLE, LOOP_WALL
    for i, (dx, dz, hx, hz) in enumerate(((h + e, 0, e, h + 2 * e), (-h - e, 0, e, h + 2 * e),
                                          (0, h + e, h, e), (0, -h - e, h, e))):
        geom = trunk.add_geom(name=f"loop_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[x + dx, 0, z + dz],
                              size=[hx, .004, hz], mass=0, density=0, rgba=(.88, .48, .12, 1))
        geom.contype = geom.conaffinity = 4


# Centre of the loop's hole in the trunk's frame: on the pin's line when the duck is seated.
LOOP_OFFSET = np.array([PIN_X - SEATED_X, 0., PIN_Z - FLOOR - dock.SEAT_Z])


class Duck(dock.Duck):
    """One WonderDuck and the rig. walk, sit and stand are the policies the robot ships with."""

    flight = None      # a flight.Flight while the fans run
    watch = None       # called after every physics step, for filming

    def __init__(self, sit_policy):
        args = infer_velocity.parse_args(["velocity", str(dock.WALK), "--collision-profile", "full"], replay=True)
        args.customize_scene = add_rig
        self.pin_goal = self.pin_target = 0.
        infer_velocity.VelocitySimulation.__init__(self, args)
        model = self.model
        self.sessions = {"walk": self.session, "sit": infer_velocity.load_session(sit_policy)}
        self.references = {}
        for name, session in self.sessions.items():
            self.adapter.validate_policy(session, name)
            self.references[name] = self.adapter.policy_reference
        self.use("walk")
        self.set_limits((.4, .3, 1.5))
        self.delay_steps = policy_calibration(dock.WALK)["delay_steps"]
        self.rig = model.body("rig").id
        self.rig_qpos, self.rig_dof = int(model.joint("rig_free").qposadr[0]), int(model.joint("rig_free").dofadr[0])
        self.pin_qpos, self.pin_dof = int(model.joint("pin").qposadr[0]), int(model.joint("pin").dofadr[0])
        self.tail_geoms = {model.geom(f"tail_{n}").id for n in ("root", "nose")}
        root = model.body_rootid
        self.robot_geoms = [g for g in range(model.ngeom) if model.geom_contype[g] == 3
                            and root[model.geom_bodyid[g]] == root[self.trunk] and g not in self.tail_geoms]
        self.mass = float(model.body_subtreemass[self.rig] + model.body_subtreemass[self.trunk])

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.flight = None
        self.pin_goal = self.pin_target = 0.
        if hasattr(self, "rig_qpos"):
            self.data.qpos[self.rig_qpos:self.rig_qpos + 7] = 0, 0, .0002, 1, 0, 0, 0
            self.data.qpos[self.pin_qpos] = 0.
            self.data.qfrc_applied[:] = 0.
            self.data.xfrc_applied[:] = 0.
            mujoco.mj_forward(self.model, self.data)

    def physics_step(self):
        step = self.model.opt.timestep
        self.pin_target += float(np.clip(self.pin_goal - self.pin_target, -PIN_SPEED * step, PIN_SPEED * step))
        push = 3000. * (self.pin_target - self.data.qpos[self.pin_qpos])
        self.data.qfrc_applied[self.pin_dof] = np.clip(push, -PIN_FORCE, PIN_FORCE)
        self.force.apply()
        self.grab.apply()
        if self.flight is not None:
            self.data.xfrc_applied[self.rig] = self.flight.step()
        self.motor.q_target[:] = self.adapter.next_targets()
        self.motor.update()
        mujoco.mj_step(self.model, self.data)
        if self.watch:
            self.watch(self)

    def lock(self, closed):
        self.pin_goal = PIN_TRAVEL if closed else 0.

    def in_rig(self):
        """Position and rotation of the trunk in the rig's frame."""
        rig = self.data.xmat[self.rig].reshape(3, 3)
        trunk = self.data.xmat[self.trunk].reshape(3, 3)
        return rig.T @ (self.data.xpos[self.trunk] - self.data.xpos[self.rig]), rig.T @ trunk

    @property
    def loop_error(self):
        """How far the loop's centre is from the pin's line: x, y, z in metres."""
        position, rotation = self.in_rig()
        return position + rotation @ LOOP_OFFSET - (PIN_X, 0., PIN_Z)

    @property
    def connected(self):
        """A switch under the tail, pressed only when the tail is right back and down. The routine reads it the way
        it reads the charging voltage at the dock."""
        error, (_, rotation) = self.loop_error, self.in_rig()
        return bool(abs(error[0]) < .008 and abs(error[2]) < .007 and rotation[2, 2] > .985)

    @property
    def locked(self):
        """The pin is through, with the loop round it."""
        error = self.loop_error
        return bool(self.data.qpos[self.pin_qpos] > PIN_TRAVEL - .004 and abs(error[0]) < .0055 and abs(error[2]) < .0055)

    @property
    def pin_out(self):
        return bool(self.data.qpos[self.pin_qpos] < .004)

    @property
    def rig_upright(self):
        return bool(self.data.xmat[self.rig][8] > .98)

    def balance_point(self):
        """Centre of mass of duck and rig together, in the rig's frame."""
        model, data = self.model, self.data
        rig, duck = model.body_subtreemass[self.rig], model.body_subtreemass[self.trunk]
        centre = (rig * data.subtree_com[self.rig] + duck * data.subtree_com[self.trunk]) / (rig + duck)
        return data.xmat[self.rig].reshape(3, 3).T @ (centre - data.xpos[self.rig])
