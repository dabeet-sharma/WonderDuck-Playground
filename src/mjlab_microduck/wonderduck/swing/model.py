"""The swing: a frame, four cords, and a seat strapped to the WonderDuck's back.

On each side, a front and a back cord run from the seat to one point on the
frame. This V keeps the seat square to the cords. A seat on two single cords,
like Microduck Playground's, let the WonderDuck rock head over heels. As in
that project the cords are tension-only springs, so they can go slack but never
push. The seat has the sizes and weights of the printable one in
hardware/swing, as simple shapes that do collide with the head and legs, so no
movement can pass through it. Microduck's own seat does not fit: it cuts into
the WonderDuck's battery.
"""

import mujoco

from mjlab_microduck.wonderduck.robot.wonderduck_contact import add_full_contacts

CORD_LENGTH = 0.42
CORD_STIFFNESS = 2000.0  # N/m for each cord.
CORD_LIMIT = CORD_LENGTH + 0.015
ANCHOR_HEIGHT = 0.75
# Where the cords tie to the seat, in the trunk frame: outside the legs.
FRONT, BACK = 0.050, -0.066
SIDE, RAIL_HEIGHT = 0.092, 0.012
MIDDLE = (FRONT + BACK) / 2
CORD_DROP = (CORD_LENGTH**2 - ((FRONT - BACK) / 2) ** 2) ** 0.5
TRUNK_HEIGHT = ANCHOR_HEIGHT - CORD_DROP - RAIL_HEIGHT - 0.001  # Cords stretch by 1 mm.
CORDS = {f"swing_cord_{end}_{side}": (x, y)
         for end, x in (("front", FRONT), ("back", BACK))
         for side, y in (("left", SIDE), ("right", -SIDE))}
SEATED_POSITION = (-MIDDLE, 0.0, TRUNK_HEIGHT)  # Trunk origin with the seat below the frame.
PETG_DENSITY = 1270.0
PRINTED_MASS = 0.197  # Both printed parts, solid.
FASTENER_MASS = 0.020  # Strap, screws and nuts.

# Legs folded under the body, head level. Right-side joints mirror the left.
SEATED = {
    "hip_yaw": 0.0, "hip_roll": 0.0, "hip_pitch": -0.4, "knee": 0.9, "ankle": 0.0,
    "neck_pitch": 0.35, "head_pitch": 0.35, "head_yaw": 0.0, "head_roll": 0.0}
LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")

_BOX, _BAR = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
_CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER
# Half sizes and middles of the parts in hardware/swing/source.
SEAT_PARTS = {
    "seat_pan": dict(type=_BOX, pos=(-0.0402, 0, -0.0395), size=(0.020, 0.022, 0.0035)),
    "seat_lip": dict(type=_BOX, pos=(-0.0217, 0, -0.034), size=(0.0015, 0.008, 0.002)),
    "seat_back": dict(type=_BOX, pos=(-0.0632, 0, -0.0025), size=(0.003, 0.024, 0.0405)),
    "seat_foot": dict(type=_BOX, pos=(-0.0632, 0, -0.056), size=(0.003, 0.015, 0.013)),
    "seat_wings": dict(type=_BOX, pos=(-0.0632, 0, 0.0275), size=(0.003, 0.043, 0.0115)),
    "seat_block": dict(type=_BOX, pos=(-0.0743, 0, -0.010), size=(0.008, 0.021, 0.006)),
    "seat_bar": dict(type=_BOX, pos=(-0.0743, 0, 0.004), size=(0.008, 0.090, 0.008)),
    **{f"seat_rib_{side}": dict(type=_BOX, pos=(-0.050, y, -0.052), size=(0.0125, 0.003, 0.0055),
                                quat=(0.9239, 0, 0.3827, 0))
       for side, y in (("left", 0.012), ("right", -0.012))},
    **{f"seat_rail_{side}": dict(type=_BOX, pos=(MIDDLE, y, 0.004), size=(0.058, 0.006, 0.008))
       for side, y in (("left", SIDE), ("right", -SIDE))},
    **{f"seat_eye_{end}_{side}": dict(type=_CYLINDER, pos=(x, y, 0.004), size=(radius, 0.008))
       for end, x, radius in (("front", FRONT, 0.0085), ("back", BACK, 0.0105))
       for side, y in (("left", SIDE), ("right", -SIDE))},
}


def seated_joint_positions():
    pose = {}
    for name, value in SEATED.items():
        if name in LEG_JOINTS:
            pose[f"left_{name}"], pose[f"right_{name}"] = value, -value or 0.0
        else:
            pose[name] = value
    return pose


def _seat_inertia():
    """Mass properties of the printed parts. The robot model ignores densities."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="seat")
    for part in SEAT_PARTS.values():
        body.add_geom(density=PETG_DENSITY, **part)
    model = spec.compile()
    seat = model.body("seat")
    scale = (PRINTED_MASS + FASTENER_MASS) / seat.mass[0]  # The shapes overlap at the joints.
    return dict(mass=seat.mass[0] * scale, inertia=seat.inertia * scale, ipos=seat.ipos, iquat=seat.iquat)


def add_swing(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Seat the robot in ``spec`` on a swing hanging still at its lowest point."""
    add_full_contacts(spec)
    trunk = spec.body("trunk_base")
    trunk.pos = SEATED_POSITION
    seat = trunk.add_body(name="swing_seat", explicitinertial=True, **_seat_inertia())
    for name, part in SEAT_PARTS.items():
        seat.add_geom(name=name, density=0, contype=1, conaffinity=3, condim=3,
                      group=2, rgba=(0.95, 0.35, 0.2, 1), **part)

    top = ANCHOR_HEIGHT
    bar = top + 0.023
    frame = {"crossbar": (0, -0.29, bar, 0, 0.29, bar)}
    for side, y in (("left", 0.28), ("right", -0.28)):
        frame[f"rail_{side}"] = (-0.43, y, 0.015, 0.43, y, 0.015)
        for end, x in (("front", 0.42), ("back", -0.42)):
            frame[f"{end}_{side}"] = (x, y, 0.015, 0, y, bar)
    for name, line in frame.items():  # For looks only; the arc stays clear of it.
        spec.worldbody.add_geom(name=f"swing_frame_{name}", type=_BAR, fromto=line, size=(0.008,),
                                contype=0, conaffinity=0, group=2, rgba=(0.45, 0.29, 0.17, 1))
    for side, y in (("left", SIDE), ("right", -SIDE)):
        spec.worldbody.add_site(name=f"swing_anchor_{side}", pos=(0, y, top), size=(0.003,))
    for name, (x, y) in CORDS.items():
        trunk.add_site(name=f"{name}_tie", pos=(x, y, RAIL_HEIGHT), size=(0.003,))
        cord = spec.add_tendon(
            name=name, stiffness=CORD_STIFFNESS, springlength=(0.0, CORD_LENGTH),
            limited=True, range=(0.0, CORD_LIMIT), width=0.0014, rgba=(0.92, 0.87, 0.7, 1),
            solref_limit=(0.02, 1.0), solimp_limit=(0.90, 0.95, 0.001, 0.5, 2.0))
        cord.wrap_site(f"swing_anchor_{'left' if y > 0 else 'right'}")
        cord.wrap_site(f"{name}_tie")
    return spec
