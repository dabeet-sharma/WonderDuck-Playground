"""The pogo stick: two pegs on a tube, with a spring and a sliding rod inside.

The duck's feet are strapped to the pegs and nothing else holds the stick. That is
on purpose. With its feet the duck can swing the stick under itself in the air, and
where the tip lands is what keeps it up. Lengths are in metres, masses in kilograms.
Sizes and masses follow the printable design in hardware/pogo-stick.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

STROKE = .045          # From fully out to the end stop.
FOOT_THICKNESS = .012
PEG_THICKNESS = .006
TUBE_RADIUS = .010
TUBE_ABOVE, TUBE_BELOW = .045, .045  # Measured from the soles.
ROD_SHOWING = STROKE + .004
HEIGHT = TUBE_BELOW + ROD_SHOWING + FOOT_THICKNESS  # Soles above the floor, spring fully out.
AXIS_X = -.008         # The rod, in the frame of the soles: below the duck's middle.
PEG = (.027, .025)     # Half length and half width.
PEG_Y = .0435
BAR_X, BAR_HEIGHT = .055, .099  # Handlebar, for looks.

JOINT = "pogo_spring"
TIP = "pogo_tip"
FRAME, ROD = "pogo", "pogo_rod"
STRAPS = ("pogo_left_strap", "pogo_right_strap")


@dataclass
class Stick:
    foot_radius: float = .035
    stiffness: float = 780.    # N/m.
    preload: float = .003      # How far the spring is squeezed when the rod is out.
    damping: float = .8        # Ns/m, a guess.
    friction: float = .6       # N, sliding, a guess.
    strap: float = .012        # Softness of the straps, as a contact time constant in seconds.
    frame_mass: float = .122  # With its screws, straps, handlebar and half of the spring.
    rod_mass: float = .034


def _weigh(body, mass, size, at=(0., 0., 0.)):
    """Explicit inertia of a box; the robot's file turns off inertia from shapes."""
    x, y, z = size
    body.mass, body.ipos, body.explicitinertial = mass, at, True
    body.inertia = [mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12]


def add_pogo_stick(spec, stick=Stick()):
    """Stand the robot in ``spec`` on a pogo stick. Lengthens its home keyframe to match."""
    box, cylinder, capsule = (getattr(mujoco.mjtGeom, f"mjGEOM_{kind}") for kind in ("BOX", "CYLINDER", "CAPSULE"))
    yellow, dark, metal, rubber = (1., .74, .1, 1.), (.13, .14, .17, 1.), (.78, .8, .84, 1.), (.93, .32, .16, 1.)
    solid = dict(contype=3, conaffinity=3, condim=3, density=0., group=2)
    ghost = dict(contype=0, conaffinity=0, density=0., group=2)

    # The frame's origin is between the soles, on top of the pegs.
    frame = spec.worldbody.add_body(name=FRAME, pos=[0., 0., HEIGHT])
    frame.add_freejoint(name=FRAME)
    _weigh(frame, stick.frame_mass, (.084, .095, .100), (.012, 0., .010))
    frame.add_geom(name="pogo_tube", type=cylinder, size=[TUBE_RADIUS, (TUBE_ABOVE + TUBE_BELOW) / 2, 0.],
                   pos=[AXIS_X, 0., (TUBE_ABOVE - TUBE_BELOW) / 2], rgba=yellow, **solid)
    for side, y in (("left", PEG_Y), ("right", -PEG_Y)):
        frame.add_geom(name=f"pogo_{side}_peg", type=box, size=[*PEG, PEG_THICKNESS / 2],
                       pos=[-.002, y, -PEG_THICKNESS / 2], rgba=yellow, **solid)
        frame.add_geom(type=box, size=[PEG[0], PEG_Y / 4, PEG_THICKNESS / 2],
                       pos=[-.002, y / 4, -PEG_THICKNESS / 2], rgba=yellow, **ghost)
        frame.add_geom(name=f"pogo_{side}_mast", type=capsule, size=[.003, 0., 0.], rgba=dark, **solid,
                       fromto=[.040, np.sign(y) * .008, -.003, BAR_X, np.sign(y) * .002, BAR_HEIGHT])
    frame.add_geom(name="pogo_handlebar", type=capsule, size=[.0035, 0., 0.], rgba=dark, **solid,
                   fromto=[BAR_X, -.042, BAR_HEIGHT, BAR_X, .042, BAR_HEIGHT])
    for y in (-.036, .036):
        frame.add_geom(type=capsule, size=[.0055, 0., 0.], rgba=rubber, **ghost,
                       fromto=[BAR_X, y - .010, BAR_HEIGHT, BAR_X, y + .010, BAR_HEIGHT])

    # Joint value: how far the spring is squeezed.
    rod = frame.add_body(name=ROD, pos=[AXIS_X, 0., -HEIGHT])
    _weigh(rod, stick.rod_mass, (.02, .02, .09), (0., 0., .04))
    rod.add_joint(name=JOINT, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0., 0., 1.], limited=True, range=[0., STROKE],
                  stiffness=stick.stiffness, springref=-stick.preload, damping=stick.damping,
                  frictionloss=stick.friction, solref_limit=[.012, 1.], armature=0.)
    rod.add_geom(name=TIP, type=cylinder, size=[stick.foot_radius, FOOT_THICKNESS / 2, 0.],
                 pos=[0., 0., FOOT_THICKNESS / 2], rgba=rubber, contype=1, conaffinity=1, condim=4, priority=2,
                 friction=[.9, .005, .0001], solref=[.008, .8], density=0., group=2)
    rod.add_geom(type=box, size=[.004, .004, (ROD_SHOWING + .02) / 2],
                 pos=[0., 0., FOOT_THICKNESS + (ROD_SHOWING + .02) / 2], rgba=metal, **ghost)
    rod.add_site(name=TIP, pos=[0., 0., 0.], size=[.002, 0, 0], group=3)

    pose, soles = _home(spec)
    for side, name in zip(("left", "right"), STRAPS):
        spec.add_exclude(bodyname1=f"{side}_ankle", bodyname2=FRAME)
        at, turn = soles[side]
        weld = spec.add_equality(name=name, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                 name1=f"{side}_ankle", name2=FRAME, solref=[stick.strap, 1.])
        weld.data = [0., 0., 0., *at, *turn, .03]  # Anchor on the frame, its pose in the foot, torque scale.
    pose[2] += HEIGHT
    key = spec.key("home")
    key.qpos = [*pose, 0., 0., HEIGHT, 1., 0., 0., 0., 0.]
    key.qvel = []
    return spec


def _home(spec):
    """The home pose with the soles on the floor, and the floor's middle as seen from each foot."""
    pose = np.array(spec.key("home").qpos)
    model = spec.copy()
    for key in list(model.keys):
        model.delete(key)
    model = model.compile()
    data = mujoco.MjData(model)
    data.qpos[:len(pose)] = pose
    mujoco.mj_kinematics(model, data)
    lowest, ankles = [], {}
    for side in ("left", "right"):
        geom = model.geom(f"{side}_foot_collision").id
        start = model.mesh_vertadr[model.geom_dataid[geom]]
        points = model.mesh_vert[start:start + model.mesh_vertnum[model.geom_dataid[geom]]]
        lowest.append((points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])[:, 2].min())
    pose[2] -= min(lowest)
    data.qpos[2] = pose[2]
    mujoco.mj_kinematics(model, data)
    for side in ("left", "right"):
        body = data.body(f"{side}_ankle")
        turn, at = np.zeros(4), np.zeros(3)
        mujoco.mju_negQuat(turn, body.xquat)
        mujoco.mju_rotVecQuat(at, -body.xpos, turn)
        ankles[side] = at, turn
    return pose, ankles
