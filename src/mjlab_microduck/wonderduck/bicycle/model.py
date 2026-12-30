"""The bicycle's dimensions and its MuJoCo model, with the duck strapped on.

Lengths are in metres, in the duck's trunk frame: x forward, y left, z up, with
the origin where Hiwonder's model puts ``trunk_base``.

The duck has no hands, so it steers with its head: the handlebars reach up and
hold two pegs on its helmet, one on each side, in line with the head's yaw axis.
The cranks sit directly on the rear wheel's axle. There is no chain and no
freewheel, so the pedals always turn with the wheel.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mujoco
import numpy as np

WHEEL_RADIUS = 0.050
TIRE_CROWN = 0.006          # radius of the tire's rounded tread
REAR_HUB = (-0.030, -0.100)  # x, z
WHEELBASE = 0.142
HEAD_ANGLE = math.radians(70.0)  # steering axis from horizontal
FORK_OFFSET = 0.008         # front axle ahead of the steering axis
CRANK = 0.015
PEDAL_Y = 0.050             # sideways distance of the feet
TRUNK_HEIGHT = WHEEL_RADIUS - REAR_HUB[1]
STEER_LIMIT = math.radians(40.0)
STEER_RATIO = 0.94         # the steering axis leans back, so the head turns a little less than the bars
STEER_PLAY = 0.011          # radians of play each way between pegs and slots
SIDE_WHEEL_X = -0.1085      # side wheels, behind the feet
SIDE_WHEEL_Y = 0.069
SIDE_WHEEL_RADIUS = 0.015

LEGS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
JOINTS = (*(f"left_{name}" for name in LEGS), "neck_pitch", "head_pitch", "head_yaw", "head_roll",
          *(f"right_{name}" for name in LEGS))
# Left-leg geometry in the x-z plane, from Hiwonder's model. The right leg is its mirror image.
HIP = np.array([0.00016, -0.0123])
THIGH = np.array([-0.035783, -0.022004])
SHIN = np.array([0.0, -0.042])
PEDAL = np.array([0.005, -0.031])  # pedal axle, seen from the ankle


@dataclass(frozen=True)
class Masses:
    """Printed parts with their metal hardware, in kilograms."""

    frame: float = 0.140   # with the saddle, bearings, bolts and straps
    fork: float = 0.080    # with the handlebars
    wheel: float = 0.052   # with the tire
    cranks: float = 0.052  # with the pedals and their bolts
    helmet: float = 0.045
    side_wheels: float = 0.018


def steering_axis():
    """Return a point on the steering axis (the front axle's nearest) and its upward direction."""
    direction = np.array([-math.cos(HEAD_ANGLE), 0.0, math.sin(HEAD_ANGLE)])
    forward = np.array([math.sin(HEAD_ANGLE), 0.0, math.cos(HEAD_ANGLE)])
    front_axle = np.array([REAR_HUB[0] + WHEELBASE, 0.0, REAR_HUB[1]])
    return front_axle - FORK_OFFSET * forward, direction


def trail():
    return (WHEEL_RADIUS * math.cos(HEAD_ANGLE) - FORK_OFFSET) / math.sin(HEAD_ANGLE)


def _wheel(body, name, radius, friction):
    """A rolling tire. The ellipsoid has the tread's crown radius where it meets the floor."""
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                  size=[radius, math.sqrt(TIRE_CROWN * radius), radius], mass=0.0, group=3,
                  contype=1, conaffinity=1, condim=6, priority=3, friction=friction,
                  rgba=[0.1, 0.1, 0.1, 1.0])


def _box_inertia(body, mass, size, position=(0.0, 0.0, 0.0)):
    x, y, z = size
    body.mass, body.ipos, body.explicitinertial = mass, position, True
    body.inertia = [mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12]


def add_bicycle(spec, *, side_wheel_gap=None, masses=Masses(), friction=0.9, rolling=0.0003, bearing=0.0015):
    """Strap the duck to the bicycle.

    ``side_wheel_gap`` adds side wheels whose lowest point is that far above
    the floor when the bicycle is upright.
    """
    trunk = spec.body("trunk_base")
    contact = [friction, 0.003, rolling]

    frame = trunk.add_body(name="bike_frame", pos=[0.0, 0.0, 0.0])
    _box_inertia(frame, masses.frame, (0.12, 0.03, 0.06), (0.010, 0.0, -0.055))
    if side_wheel_gap is not None:
        _box_inertia(frame.add_body(name="bike_side_frame", pos=[SIDE_WHEEL_X + 0.005, 0.0, -0.11]),
                     masses.side_wheels, (0.02, 0.14, 0.02))
        for side, y in (("left", SIDE_WHEEL_Y), ("right", -SIDE_WHEEL_Y)):
            wheel = frame.add_body(name=f"bike_{side}_side_wheel", pos=[
                SIDE_WHEEL_X, y, -TRUNK_HEIGHT + SIDE_WHEEL_RADIUS + side_wheel_gap])
            _box_inertia(wheel, 0.004, (0.026, 0.006, 0.026))
            wheel.add_joint(name=f"bike_{side}_side_wheel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                            damping=1e-6)
            _wheel(wheel, f"bike_{side}_side_wheel", SIDE_WHEEL_RADIUS, contact)

    rear = trunk.add_body(name="bike_rear_wheel", pos=[REAR_HUB[0], 0.0, REAR_HUB[1]])
    mass = masses.wheel + masses.cranks
    spin = 0.6 * masses.wheel * WHEEL_RADIUS**2 + masses.cranks * CRANK**2
    across = spin / 2 + masses.cranks * 0.03**2
    rear.mass, rear.inertia, rear.explicitinertial = mass, [across, spin, across], True
    rear.ipos = [0.0, 0.0, 0.0]  # otherwise MuJoCo puts the mass at the trunk instead of the axle
    rear.add_joint(name="bike_rear_wheel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                   damping=1e-5, frictionloss=bearing)
    _wheel(rear, "bike_rear_tire", WHEEL_RADIUS, contact)

    base, direction = steering_axis()
    fork = trunk.add_body(name="bike_fork", pos=base)
    _box_inertia(fork, masses.fork, (0.03, 0.10, 0.16), 0.11 * direction)
    fork.add_joint(name="bike_steer", type=mujoco.mjtJoint.mjJNT_HINGE, axis=direction, limited=True,
                   range=[-STEER_LIMIT, STEER_LIMIT], damping=2e-4, frictionloss=0.002, armature=1e-5)
    front = fork.add_body(name="bike_front_wheel", pos=[
        FORK_OFFSET * math.sin(HEAD_ANGLE), 0.0, FORK_OFFSET * math.cos(HEAD_ANGLE)])
    spin = 0.6 * masses.wheel * WHEEL_RADIUS**2
    front.mass, front.inertia, front.explicitinertial = masses.wheel, [spin / 2, spin, spin / 2], True
    front.ipos = [0.0, 0.0, 0.0]
    front.add_joint(name="bike_front_wheel", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0],
                    damping=1e-5, frictionloss=bearing / 2)
    _wheel(front, "bike_front_tire", WHEEL_RADIUS, contact)

    helmet = spec.body("head_roll").add_body(name="bike_helmet", pos=[0.0, 0.0, 0.040])
    _box_inertia(helmet, masses.helmet, (0.10, 0.10, 0.05))

    # The pegs turn the handlebars with the head, apart from a little play.
    play = fork.add_body(name="bike_steer_play", pos=0.2 * direction)
    _box_inertia(play, 0.002, (0.01, 0.10, 0.01))
    play.add_joint(name="bike_steer_play", type=mujoco.mjtJoint.mjJNT_HINGE, axis=direction, limited=True,
                   range=[-STEER_PLAY, STEER_PLAY], damping=5e-4, armature=1e-5)
    spec.add_tendon(name="bike_pegs").wrap_joint("head_yaw", 1.0)
    pegs = spec.tendon("bike_pegs")
    pegs.wrap_joint("bike_steer", -STEER_RATIO)
    pegs.wrap_joint("bike_steer_play", -1.0)
    spec.add_equality(name="bike_pegs", type=mujoco.mjtEq.mjEQ_TENDON, name1="bike_pegs",
                      solref=[0.01, 1.0], data=[0.0] * 11)

    # Each foot is strapped to a pedal that turns freely on its axle.
    for side, y, sign in (("left", PEDAL_Y, 1.0), ("right", -PEDAL_Y, -1.0)):
        rear.add_site(name=f"bike_{side}_pin", pos=[0.0, y, sign * CRANK], size=[0.002, 0, 0], group=3)
        spec.body(f"{side}_ankle").add_site(name=f"bike_{side}_sole", size=[0.002, 0, 0], group=3,
                                            pos=[PEDAL[0], 0.0, PEDAL[1]])
        spec.add_equality(name=f"bike_{side}_pedal", type=mujoco.mjtEq.mjEQ_CONNECT,
                          objtype=mujoco.mjtObj.mjOBJ_SITE, name1=f"bike_{side}_pin",
                          name2=f"bike_{side}_sole", solref=[0.01, 1.0])
    return spec
