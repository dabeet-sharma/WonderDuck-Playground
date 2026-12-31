"""The rope: turned about a level axis by two posts, one on each side of the duck.

The duck has no arms, so a small machine turns the rope for it. The rope comes down in
front of the duck, sweeps back along the floor under its feet, and goes up behind it.
Lengths are in metres.
"""

import math

import mujoco
import numpy as np

RADIUS = .26           # From the axis to the middle of the rope.
THICKNESS = .004
SKIM = .004            # The rope's middle above the floor at its lowest.
AXIS_HEIGHT = RADIUS + SKIM
SPAN = .56             # Between the posts.
TURNS = 1.6            # Per second.
SHADOW = "rope_shadow"  # What the fast simulator measures distances to.
JOINT, ROPE = "rope_turn", "rope"
MASS = .012
PIECES = 14


PARK = 1.2             # Where the rope waits: behind the duck, this far past the bottom, radians.
SPEED_UP = 25.         # rad/s per second.
TAU = 2 * math.pi


class Turner:
    """Turns many ropes: from the parked place up to speed, round, and back to a stop after the last skip.

    ``angle`` is 0 at the bottom and grows; ``step`` gives the speed for the next control step.
    """

    def __init__(self, count):
        self.angle, self.speed, self.wanted = np.full(count, PARK), np.zeros(count), np.zeros(count)
        self.left = np.zeros(count, int)  # Passes under the duck still to come.

    def park(self, ids):
        self.angle[ids], self.speed[ids], self.left[ids] = PARK, 0., 0

    def start(self, ids, turns, passes):
        """Begin to turn at ``turns`` per second, and stop after ``passes`` passes."""
        self.wanted[ids], self.left[ids] = TAU * turns, passes

    def turning(self):
        return (self.left > 0) | (self.speed > 0)

    def step(self, dt):
        """Advance by one control step. Returns the speed held during it and which ropes went through the bottom."""
        going = self.left > 0
        faster = np.minimum(self.speed + SPEED_UP * dt, self.wanted)
        to_go = np.clip(PARK - self.angle, 0, None)
        slower = np.minimum(self.speed, np.maximum(6. * to_go, np.where(to_go > .02, .3, 0)))
        slower = np.where(to_go < .02, 0., slower)
        self.speed = np.where(going, faster, slower)
        self.angle = self.angle + self.speed * dt
        passed = self.angle >= TAU
        self.angle = np.where(passed, self.angle - TAU, self.angle)
        self.left = self.left - (passed & going)
        return self.speed, passed

    def before_bottom(self):
        """Seconds until the rope is at the bottom next, or a long time if it won't be."""
        wanted = np.maximum(self.wanted, 1e-6)
        slow = np.clip(wanted - self.speed, 0, None) ** 2 / (2 * SPEED_UP * wanted)  # Lost while speeding up.
        return np.where(self.left > 0, (TAU - self.angle) / wanted + slow, 1e3)


def add_shadow(spec):
    """A straight piece of rope that touches nothing, for the fast simulator to move."""
    spec.worldbody.add_geom(name=SHADOW, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[THICKNESS / 2, .12, 0.],
                            pos=[0., 0., 5.], quat=[math.sqrt(.5), math.sqrt(.5), 0., 0.],
                            contype=0, conaffinity=0, density=0., group=2)


def shape(y):
    """How far from the axis the rope is at ``y``: flat in the middle, round at the ends."""
    edge = np.clip((np.abs(y) - .10) / (SPAN / 2 - .10), 0, 1)
    return RADIUS * np.sqrt(np.clip(1 - edge**2, 0, 1)) ** .7


def add_rope(spec, angle=PARK, x=0., solid=True):
    """Two posts and a rope between them, on one joint. ``angle`` is 0 with the rope at the bottom.

    Whoever runs the simulation turns the joint."""
    capsule, cylinder, box = (getattr(mujoco.mjtGeom, f"mjGEOM_{kind}") for kind in ("CAPSULE", "CYLINDER", "BOX"))
    red, dark, white = (.86, .2, .18, 1.), (.16, .17, .2, 1.), (.95, .95, .92, 1.)
    ghost = dict(contype=0, conaffinity=0, density=0., group=2)
    for y in (-SPAN / 2 - .02, SPAN / 2 + .02):
        spec.worldbody.add_geom(type=box, size=[.05, .03, .004], pos=[x, y, .004], rgba=dark, **ghost)
        spec.worldbody.add_geom(type=cylinder, size=[.008, AXIS_HEIGHT / 2, 0.], pos=[x, y, AXIS_HEIGHT / 2],
                                rgba=dark, **ghost)
        spec.worldbody.add_geom(type=box, size=[.016, .012, .016], pos=[x, y, AXIS_HEIGHT], rgba=white, **ghost)
    rope = spec.worldbody.add_body(name=ROPE, pos=[x, 0., AXIS_HEIGHT])
    # Angle 0 hangs straight down; a positive turn about y moves the bottom towards -x.
    rope.add_joint(name=JOINT, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0., 1., 0.], ref=0., damping=1e-5)
    rope.mass, rope.ipos, rope.explicitinertial = MASS, [0., 0., -RADIUS * .8], True
    rope.inertia = [MASS * SPAN**2 / 12, 1e-6, MASS * SPAN**2 / 12]
    ys = np.linspace(-SPAN / 2, SPAN / 2, PIECES + 1)
    # Finer where it bends.
    ys = np.sign(ys) * (SPAN / 2) * (np.abs(ys) / (SPAN / 2)) ** .75
    touch = dict(contype=3, conaffinity=3, condim=3, friction=[.4, .005, .0001]) if solid else dict(contype=0, conaffinity=0)
    for a, b in zip(ys[:-1], ys[1:]):
        rope.add_geom(type=capsule, size=[THICKNESS / 2, 0., 0.], rgba=red, density=0., group=2,
                      fromto=[0., a, -float(shape(a)), 0., b, -float(shape(b))], **touch)
    for key in spec.keys:  # One more joint.
        key.qpos = [*key.qpos, angle]
