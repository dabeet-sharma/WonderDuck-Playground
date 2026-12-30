"""A small skateboard, sized for the WonderDuck's own footprint.

The duck stands sideways, as skaters do, with its left foot in front. Leaning
the deck turns both axles through their tilted pivots, so the board steers like
a real one. Lengths are in metres, masses in kilograms. Sizes and masses follow
the printable design in hardware/skateboard.
"""

import math

import mujoco

DECK = (.170, .062, .006)      # Length, width, thickness.
DECK_TOP = .033                # Above the floor. Leaves 5 mm between deck and wheels.
WHEEL_RADIUS = .011
WHEEL_WIDTH = .010
WHEELBASE = .110
TRACK = .048                   # Between the middles of the left and right wheel.
PIVOT_TILT = math.radians(45)  # Of the steering axis: 1 degree of lean, 1 degree of steer.
PIVOT_OFFSET = .005            # The steering axis passes this far from the axle, up and inward.
TRUCK_STIFFNESS = .3           # Nm/rad for each truck. Softer turns tighter but holds the duck less well.
MAX_STEER = .2                 # The pivots stop here, before the deck can touch a wheel.
TRUCK_DAMPING = .004
# Rolling resistance of 1% of the weight, a guess for small hard wheels on a smooth
# floor: 0.01 * 0.93 kg * 9.81 * wheel radius, shared by four wheels.
BEARING_FRICTION = 2.5e-4      # Nm for each wheel.
BEARING_DAMPING = 1e-6
DECK_MASS, TRUCK_MASS, WHEEL_MASS = .0691, .0103, .0079
MASS = DECK_MASS + 2 * TRUCK_MASS + 4 * WHEEL_MASS


def _weigh(body, mass, x, y, z):
    """Give a body the inertia of a solid box, or of a wheel that fills it.

    The robot's file turns off inertia from shapes, so it has to be explicit.
    """
    body.mass, body.explicitinertial = mass, True
    body.ipos = [0., 0., 0.]  # Otherwise MuJoCo puts the mass off by the body's own position.
    body.inertia = [mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12]


def add_skateboard(spec, prefix=""):
    """Add a free skateboard that rolls along its own x axis."""
    length, width, thickness = DECK
    board = spec.worldbody.add_body(name=f"{prefix}skateboard", pos=[0., 0., DECK_TOP - thickness / 2])
    board.add_freejoint(name=f"{prefix}skateboard")
    _weigh(board, DECK_MASS, length, width, thickness)
    box, cylinder = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    solid = dict(contype=1, conaffinity=1, condim=3, friction=[1., .005, .0001])
    ghost = dict(contype=0, conaffinity=0, group=2)
    board.add_geom(name=f"{prefix}deck", type=box, size=[length / 2 - width / 2, width / 2, thickness / 2],
                   rgba=[.10, .11, .13, 1.], **solid)
    for end in (-1, 1):
        # Round nose and tail, and a coloured edge below the grip.
        board.add_geom(type=cylinder, size=[width / 2, thickness / 2, 0.], pos=[end * (length - width) / 2, 0., 0.],
                       rgba=[.10, .11, .13, 1.], **ghost)
        board.add_geom(type=cylinder, size=[width / 2 + .0008, .001, 0.],
                       pos=[end * (length - width) / 2, 0., -thickness / 2], rgba=[1., .55, .1, 1.], **ghost)
    board.add_geom(type=box, size=[(length - width) / 2, width / 2 + .0008, .001],
                   pos=[0., 0., -thickness / 2], rgba=[1., .55, .1, 1.], **ghost)

    axle = WHEEL_RADIUS - (DECK_TOP - thickness / 2)
    for name, end in (("front", 1), ("rear", -1)):
        truck = board.add_body(name=f"{prefix}{name}_truck", pos=[end * WHEELBASE / 2, 0., axle])
        _weigh(truck, TRUCK_MASS, .014, TRACK, .014)
        truck.add_joint(name=f"{prefix}{name}_steer", type=mujoco.mjtJoint.mjJNT_HINGE,
                        axis=[math.cos(PIVOT_TILT), 0., end * math.sin(PIVOT_TILT)],
                        pos=[-end * math.sin(PIVOT_TILT) * PIVOT_OFFSET, 0., math.cos(PIVOT_TILT) * PIVOT_OFFSET],
                        stiffness=TRUCK_STIFFNESS, damping=TRUCK_DAMPING, armature=1e-6,
                        range=[-MAX_STEER, MAX_STEER], limited=True)
        truck.add_geom(type=cylinder, size=[.0025, (TRACK - WHEEL_WIDTH) / 2, 0.],
                       quat=[math.sqrt(.5), math.sqrt(.5), 0., 0.], contype=0, conaffinity=0,
                       rgba=[.75, .77, .8, 1.], group=2)
        truck.add_geom(type=box, size=[.008, .010, (DECK_TOP - thickness - WHEEL_RADIUS) / 2 - .001],
                       pos=[0., 0., (DECK_TOP - thickness - WHEEL_RADIUS) / 2 - .001],
                       rgba=[.75, .77, .8, 1.], **ghost)
        for side_name, side in (("left", 1), ("right", -1)):
            wheel = truck.add_body(name=f"{prefix}{name}_{side_name}_wheel", pos=[0., side * TRACK / 2, 0.])
            # A solid disc: half of m r^2 about the axle.
            _weigh(wheel, WHEEL_MASS, WHEEL_RADIUS * math.sqrt(3), WHEEL_WIDTH, WHEEL_RADIUS * math.sqrt(3))
            wheel.add_joint(name=f"{prefix}{name}_{side_name}_wheel", type=mujoco.mjtJoint.mjJNT_HINGE,
                            axis=[0., 1., 0.], damping=BEARING_DAMPING, frictionloss=BEARING_FRICTION)
            wheel.add_geom(name=f"{prefix}{name}_{side_name}_wheel", type=cylinder,
                           size=[WHEEL_RADIUS, WHEEL_WIDTH / 2, 0.], quat=[math.sqrt(.5), math.sqrt(.5), 0., 0.],
                           rgba=[1., .82, .2, 1.], **solid)
            wheel.add_geom(type=box, size=[WHEEL_RADIUS * .85, WHEEL_WIDTH / 2 + .0003, .0012],
                           rgba=[.95, .95, .95, 1.], **ghost)
    return board
