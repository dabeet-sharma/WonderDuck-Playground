"""Clip-on inline skates: two free-spinning wheels in line under each foot.

One wheel sits in front of the foot and one behind it, so the duck stands only
14 mm higher than without skates. The wheels have no motor.
"""

from dataclasses import dataclass

import mujoco

SIDES = ("left", "right")
WHEELS = ("front", "rear")


@dataclass(frozen=True)
class SkateCfg:
    wheel_radius: float = .012
    tyre_half_width: float = .003   # Round tyre profile, so that a tilted leg still rolls.
    wheel_mass: float = .0035       # With its bearing.
    axle_spacing: float = .076      # The foot is 54 mm long, so the wheels clear it.
    sole_height: float = .014       # Sole of the foot above the floor.
    frame_mass: float = .008
    # Middle of the foot, relative to the model's foot frame. Mirrored for the right foot.
    centre: tuple = (.007, .0016)


# How far a leg can really spread and point outwards. Checked with the exact shapes of all
# parts: beyond this the hip meets the body, although the servos could turn further.
MAX_SPREAD, MAX_TOE_OUT = .32, .32


def wheel_names(prefix=""):
    return [f"{prefix}passive_{side}_{wheel}_wheel" for side in SIDES for wheel in WHEELS]


def _named(items, name):
    """Look a part up by going through the list: after parts were deleted, the lookup by name can be off."""
    return next(item for item in items if item.name == name)


def fit_hips(spec):
    """Correct the hips for wide strokes.

    The collision shapes are convex, which fills the hollow under the body. They stop
    a leg at 4 degrees of spread, where the real parts have room up to 19 degrees.
    """
    for side, mirror in zip(SIDES, (1, -1)):
        spec.add_exclude(name=f"{side}_hip_room", bodyname1="trunk_base", bodyname2=f"{side}_hip_roll")
        for part, limit, sign in (("hip_roll", MAX_SPREAD, mirror), ("hip_yaw", MAX_TOE_OUT, -mirror)):
            joint = _named(spec.joints, f"{side}_{part}")
            low, high = joint.range
            joint.range = (low, min(high, limit)) if sign > 0 else (max(low, -limit), high)
    return spec


def _set_mass(body, mass, centre=(0., 0., 0.), *, box=None, disc=None):
    if box:
        x, y, z = box
        inertia = [mass / 12 * v for v in (y*y + z*z, x*x + z*z, x*x + y*y)]
    else:
        radius, width = disc
        across = mass * (3 * radius**2 + width**2) / 12
        inertia = [across, mass * radius**2 / 2, across]
    body.explicitinertial, body.mass, body.ipos, body.inertia = True, mass, centre, inertia


def add_skates(spec: mujoco.MjSpec, cfg: SkateCfg = SkateCfg()) -> mujoco.MjSpec:
    """Mount a pair of skates on an uncompiled WonderDuck."""
    fit_hips(spec)
    axle = cfg.wheel_radius - cfg.sole_height  # Below the sole.
    for side, mirror in zip(SIDES, (1, -1)):
        foot = _named(spec.bodies, f"{side}_foot")
        x, y = cfg.centre[0], mirror * cfg.centre[1]
        rail = cfg.axle_spacing / 2 - .001
        # The robot model takes masses from its files, never from shapes, so give them here.
        # (Shapes below are for looks, except the wheels' "collision" ones.)
        frame = foot.add_body(name=f"{side}_skate", pos=(x, y, 0.))
        _set_mass(frame, cfg.frame_mass, (0., 0., -.004), box=(.076, .026, .01))
        frame.add_geom(
            name=f"{side}_skate_plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=(.026, .015, .002),
            pos=(0, 0, -.002), contype=0, conaffinity=0, group=2,
            rgba=(.95, .35, .15, 1))
        for part, offset in (("inner", -.0055), ("outer", .0055)):
            frame.add_geom(
                name=f"{side}_skate_rail_{part}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(rail + .004, .001, .003), pos=(0, mirror * offset, axle + .001),
                contype=0, conaffinity=0, group=2, rgba=(.95, .35, .15, 1))
        for wheel, sign in zip(WHEELS, (1, -1)):
            body = frame.add_body(name=f"{side}_{wheel}_wheel",
                                  pos=(sign * cfg.axle_spacing / 2, 0., axle))
            _set_mass(body, cfg.wheel_mass, disc=(cfg.wheel_radius, .006))
            # "passive_" keeps the joint out of the policy's inputs and outputs.
            body.add_joint(name=f"passive_{side}_{wheel}_wheel", type=mujoco.mjtJoint.mjJNT_HINGE,
                           axis=(0, 1, 0), armature=1e-6, damping=0., frictionloss=3e-4)
            body.add_geom(
                name=f"{side}_{wheel}_wheel_collision", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                size=(cfg.wheel_radius, cfg.tyre_half_width, cfg.wheel_radius),
                condim=3, friction=(.9, .005, .0001), priority=2,
                contype=1, conaffinity=3, group=3, rgba=(.1, .1, .12, 1))
            for name, size, colour in (("tyre", (cfg.wheel_radius, .0022, 0), (.1, .1, .12, 1)),
                                       ("hub", (cfg.wheel_radius * .62, .0026, 0), (.95, .95, .95, 1)),
                                       ("spoke", None, (.95, .35, .15, 1))):
                if size is None:  # Makes the rotation visible.
                    body.add_geom(name=f"{side}_{wheel}_{name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                  size=(cfg.wheel_radius * .55, .0029, .0012), contype=0,
                                  conaffinity=0, group=2, rgba=colour)
                else:
                    body.add_geom(name=f"{side}_{wheel}_{name}",
                                  type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=size,
                                  quat=(.70710678, .70710678, 0, 0), contype=0, conaffinity=0,
                                  group=2, rgba=colour)
    return spec
