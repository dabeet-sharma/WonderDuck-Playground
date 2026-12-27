"""Ducks in go-karts, in MuJoCo. Each duck really sits in its kart and moves it only by pushing the two pedals.

Kart frame: metres, origin on the floor below the duck's hips, x forward, y left, z up. In the kart's CAD files that is
x = -Y and y = X.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path

import mujoco
import numpy as np
import trimesh

from mjlab_microduck.wonderduck.actuator.servo_controller import ServoController
from mjlab_microduck.wonderduck.cpu_actuator import load_wonderduck_model
from mjlab_microduck.wonderduck.kart.pose import FootDriver, JOINTS, driving_pose
from mjlab_microduck.wonderduck.robot.contact_profiles import apply_contact_profile
from mjlab_microduck.wonderduck.robot.resources import BAM_DEFAULT_KP_FW, ROBOT_DIRECTORY

PAINTS = (.86, .27, .17, 1.), (.10, .55, .56, 1.)     # for pictures, to tell two karts apart
PRINTED_PARTS = Path(__file__).resolve().parents[4] / "hardware/wonderkart/print"
PHYSICS_DT, CONTROL_STEPS = .005, 4
SEAT_HEIGHT = .0915                # the duck's trunk origin above the floor, on 1 mm of foam
WHEEL_RADIUS, HALF_TRACK, REAR_AXLE = .032, .0682, -.055
PEDAL_TRAVEL = math.radians(10.)
MASS = .555                        # printed parts, battery, motors, electronics and screws, without wheels and pedals
LINES, PLATE = ((.03, .62, .25, 1.), (.08, .31, .86, 1.)), (.84, .14, .62, 1.)


@dataclass
class Motor:
    """A 6 V, 100:1 N20 gear motor from its published figures, on four NiMH cells behind a DRV8833."""
    volts: float = 4.6
    stall: float = .167            # N m at 6 V
    free: float = 32.5             # rad/s at 6 V
    friction: float = .008         # N m

    def torque(self, duty, speed):
        """Slow decay: with no duty the shorted motor brakes."""
        return self.stall * (duty * self.volts / 6. - speed / self.free)

    @property
    def top_speed(self):
        return self.free * self.volts / 6. * WHEEL_RADIUS


@dataclass
class KartSetup:
    motors: tuple = field(default_factory=lambda: (Motor(), Motor()))
    grip: float = .8               # rear tires on the floor
    seat_grip: float = .6
    servo_volts: float = 7.7
    delay: int = 4                 # physics steps between a command and the servos


def _box(body, name, low, high, **options):
    low, high = np.array(low) / 1000, np.array(high) / 1000
    settings = dict(density=0., friction=(.5, .005, .0001), rgba=(.86, .27, .17, 1.)) | options
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=(high - low) / 2, pos=(high + low) / 2, **settings)


def _still(body, mass, pos, inertia):
    body.explicitinertial, body.mass, body.ipos, body.inertia = True, mass, pos, inertia


def kart_spec(setup, plate, paint=None):
    spec = mujoco.MjSpec()
    kart = spec.worldbody.add_body(name="kart")
    kart.add_freejoint(name="kart")
    _still(kart, MASS, (.020, 0., .034), (1.3e-3, 3.4e-3, 4.2e-3))
    seat = dict(friction=(setup.seat_grip, .005, .0001), priority=2, solref=(.01, 1.), rgba=(.94, .92, .87, 1.))
    # Boxes in millimetres, as drawn in hardware/wonderkart/source.
    _box(kart, "floor", (-66, -89, 8), (90, 89, 12))
    _box(kart, "neck", (90, -27, 8), (166, 27, 54))
    _box(kart, "bumper", (169, -68, 8), (180, 68, 24))
    _box(kart, "beam", (121, -73, 54), (143, 73, 62))
    for side, s in (("left", 1), ("right", -1)):
        _box(kart, f"rib_{side}", (-5, 20 * s - 2, 12), (105, 20 * s + 2, 27))
    _box(kart, "hood", (112, -18, 62), (146, 18, 69))
    _box(kart, "axle", (-66, -50, 12), (-44, 50, 38))
    _box(kart, "seat_rear", (-61, -31, 38), (-15, 31, 56), **seat)
    _box(kart, "seat_front", (-12, -28, 50), (18, 28, 62), **seat)
    _box(kart, "seat_box", (-43, -31, 12), (30, 31, 50), rgba=seat["rgba"])
    _box(kart, "seat_back", (-69, -42, 50), (-61, 42, 127), **seat)
    _box(kart, "plate", (-72, -55, 88), (-69, 55, 128), rgba=plate)
    _box(kart, "column", (40, -8, 40), (52, 8, 62), rgba=(.17, .18, .2, 1.))
    for side, s in (("left", 1), ("right", -1)):
        y = sorted((s * 35, s * 39.5))
        _box(kart, f"bolster_{side}", (-66, y[0], 50), (-46, y[1], 80), **seat)
        y = sorted((s * 82.5, s * 89))
        _box(kart, f"pod_{side}", (-10, y[0], 12), (78, y[1], 28))
        # Rear wheel and its motor.
        wheel = kart.add_body(name=f"wheel_{side}", pos=(REAR_AXLE, s * HALF_TRACK, WHEEL_RADIUS))
        _still(wheel, .032, (0., 0., 0.), (1.2e-5, 2.2e-5, 1.2e-5))
        joint = wheel.add_joint(name=f"wheel_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0))
        joint.armature, joint.frictionloss = 2e-5, setup.motors[0 if s > 0 else 1].friction
        wheel.add_geom(name=f"wheel_{side}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(WHEEL_RADIUS, .0096, 0), density=0.,
                       quat=(math.sqrt(.5), math.sqrt(.5), 0, 0), friction=(setup.grip, .0005, .0001), priority=1, condim=4,
                       rgba=(.15, .16, .17, 1.))
        motor = spec.add_actuator(name=f"motor_{side}", target=f"wheel_{side}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_motor()
        # Front wheel on a swivelling fork that trails by 10 mm.
        fork = kart.add_body(name=f"fork_{side}", pos=(.132, s * .062, .054))
        _still(fork, .012, (-.005, 0., -.015), (2e-6, 2e-6, 2e-6))
        swivel = fork.add_joint(name=f"swivel_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1))
        swivel.damping, swivel.frictionloss = [2e-5, 0, 0], 2e-4
        front = fork.add_body(name=f"front_{side}", pos=(-.010, 0., -.034))
        _still(front, .018, (0., 0., 0.), (2.5e-6, 4.4e-6, 2.5e-6))
        roll = front.add_joint(name=f"front_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0))
        roll.frictionloss = 1e-4
        front.add_geom(name=f"front_{side}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=(.020, .0085, .020), density=0.,
                       friction=(.45, .0003, .0001), priority=1, condim=4, rgba=(.93, .92, .88, 1.))
        spec.add_exclude(bodyname1="kart", bodyname2=f"front_{side}")
        # The pedal, hinged at the floor, with its return spring.
        pedal = kart.add_body(name=f"pedal_{side}", pos=(.093, s * .046, .017))
        _still(pedal, .014, (-.003, -s * .008, .028), (5e-6, 4e-6, 2e-6))
        hinge = pedal.add_joint(name=f"pedal_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), limited=True,
                                range=(0, PEDAL_TRAVEL))
        # 0.45 N/mm at 19 mm from the hinge, squeezed 1 mm at rest.
        hinge.stiffness, hinge.springref = [.45e3 * .019 ** 2, 0, 0], -.001 / .019
        hinge.damping, hinge.frictionloss = [5e-4, 0, 0], 2e-3
        pedal.add_geom(name=f"pedal_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, size=(.002, .0146, .0265), density=0.,
                       pos=(-.003, 0., .0305), friction=(.5, .005, .0001), priority=2, rgba=(.96, .77, .09, 1.))
    if paint:
        dress(spec, plate, paint)
    return spec


def dress(spec, plate, paint):
    """Show the printed parts in place of the simple shapes that touch things."""
    for geom in spec.geoms:
        geom.group = 3
    white, yellow, dark = (.94, .92, .87, 1.), (.96, .77, .09, 1.), (.15, .16, .17, 1.)
    h = math.sqrt(.5)
    along, left, right = (h, 0., 0., h), (h, -h, 0., 0.), (h, h, 0., 0.)       # the parts' own axes in the kart's
    tilt = (math.cos(math.radians(15)), math.sin(math.radians(15)), 0., 0.)
    column = np.zeros(4)
    mujoco.mju_mulQuat(column, np.array(along), np.array(tilt))
    parts = [("kart", name, (0., 0., 0.), along, colour) for name, colour in dict(
        chassis=paint, beam=paint, console=paint, seat=white, plate=plate).items()]
    parts.append(("kart", "steering_wheel", (.047, 0., .058), column, dark))
    for side, s, turn in (("left", 1, left), ("right", -1, right)):
        parts += [(f"fork_{side}", "fork_x2", (0., 0., 0.), along, yellow), (f"front_{side}", "front_wheel_x2", (0., 0., 0.), turn, white),
                  (f"wheel_{side}", "rear_rim_x2", (0., s * (.0534 - HALF_TRACK), 0.), turn, yellow),
                  (f"wheel_{side}", "tire_tpu_x2", (0., s * (.0534 - HALF_TRACK), 0.), turn, dark),
                  (f"pedal_{side}", f"pedal_{side}", (0., 0., 0.), along, yellow)]
    for body, name, pos, quat, colour in parts:
        if spec.mesh(name) is None:
            spec.add_mesh(name=name, file=str(PRINTED_PARTS / f"{name}.stl"), scale=(.001,) * 3)
        geom = spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=0, conaffinity=0, group=2)
        geom.density, geom.rgba, geom.pos, geom.quat = 0., colour, pos, quat


@lru_cache
def hull(path):
    shape = trimesh.load_mesh(path).convex_hull
    return shape.vertices.ravel().tolist(), shape.faces.ravel().tolist()


@lru_cache
def coarse(path, cell=.0007):
    """The shape with everything finer than `cell` merged: enough for pictures, with far fewer faces."""
    shape = trimesh.load_mesh(path)
    _, first, index = np.unique(np.round(shape.vertices / cell).astype(int), axis=0, return_index=True, return_inverse=True)
    faces = index.reshape(-1)[shape.faces]
    a, b, c = faces.T
    return shape.vertices[first].ravel().tolist(), faces[(a != b) & (b != c) & (c != a)].ravel().tolist()


def duck_spec(looks=True):
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIRECTORY / "mujoco/scene_visual.xml"))
    apply_contact_profile(spec, wonderduck=True, profile="full")
    for geom in list(spec.geoms):
        shown = looks and geom.group == 2
        if geom.name == "ground" or (not shown and geom.contype == geom.conaffinity == 0):
            spec.delete(geom)
    for light in list(spec.lights):
        spec.delete(light)
    for camera in list(spec.cameras):
        spec.delete(camera)
    for key in list(spec.keys):
        spec.delete(key)
    used = {geom.meshname for geom in spec.geoms}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
    drawn = {geom.meshname for geom in spec.geoms if not geom.contype}
    for mesh in spec.meshes:
        # MuJoCo collides meshes by their convex hulls anyway; loading only those saves 2 GB.
        shape = coarse if mesh.name in drawn else hull
        mesh.uservert, mesh.userface = shape(ROBOT_DIRECTORY / "meshes" / mesh.file)
        mesh.file = ""
        if mesh.name in drawn:
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for geom in spec.geoms:
        if geom.contype:
            geom.group, geom.rgba = 3 if looks else 1, (.95, .78, .22, 1.)
    for actuator in list(spec.actuators):
        if actuator.target.startswith("passive_"):
            continue
        joint = spec.joint(actuator.target)
        actuator.set_to_motor()
        actuator.forcelimited, actuator.ctrllimited, actuator.gear = False, False, [1., 0, 0, 0, 0, 0]
        joint.damping, joint.frictionloss = np.zeros((3, 1)), 0.
        joint.solref_friction, joint.solimp_friction = (-5e4, -2e2), (.99, .9999, .001, .5, 2.)
    spec.body("camera").add_camera(name="eye", fovy=62.2, quat=(.5, .5, -.5, -.5))      # looks along x, with z up
    return spec


def add_strap(spec, prefix):
    """The hook-and-loop strap round the duck's body, through the slots in the backrest, with 1 mm of slack."""
    kart, trunk = spec.body(prefix + "kart"), spec.body(prefix + "trunk_base")
    for side, s in (("left", 1), ("right", -1)):
        kart.add_site(name=f"{prefix}slot_{side}", pos=(-.061, s * .0385, .100), group=4)
        trunk.add_site(name=f"{prefix}strap_{side}", pos=(.028, s * .0385, .100 - SEAT_HEIGHT), group=4)
        strap = spec.add_tendon(name=f"{prefix}strap_{side}", limited=True, range=(0., .090), solref_limit=(.02, 1.),
                                rgba=(.17, .18, .2, 1.), width=.003)
        strap.wrap_site(f"{prefix}slot_{side}")
        strap.wrap_site(f"{prefix}strap_{side}")


class Kart:
    """One duck and its kart inside a World."""

    def __init__(self, world, prefix, setup):
        model, data = world.model, world.data
        self.world, self.setup, self.prefix = world, setup, prefix
        name = lambda text: prefix + text
        self.body, self.trunk = model.body(name("kart")).id, model.body(name("trunk_base")).id
        self.root = model.joint(name("kart")).qposadr[0]
        self.duck_root = model.joint(name("root_freejoint")).qposadr[0]
        self.duck_joints = np.array([model.joint(name(j)).qposadr[0] for j in JOINTS])
        self.pedals = [model.joint(name(f"pedal_{side}")).qposadr[0] for side in ("left", "right")]
        self.wheels = [(model.actuator(name(f"motor_{side}")).id, model.joint(name(f"wheel_{side}")).dofadr[0])
                       for side in ("left", "right")]
        motor = load_wonderduck_model(BAM_DEFAULT_KP_FW, setup.servo_volts, None)
        self.servos = ServoController(motor, [name(j) for j in world.servo_names], model, data)
        self.order = [JOINTS.index(j) for j in world.servo_names]
        self.gyro = model.sensor(name("imu_ang_vel"))
        self.imu = int(self.gyro.objid[0])
        self.eye = model.camera(name("eye")).id
        self.camera_body = model.body(name("camera")).id
        self.own_geoms = {g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]]
                          in (model.body_rootid[self.body], model.body_rootid[self.trunk])}
        self.wanted, self.head, self.duty = (0., 0.), (0., 0., 0., 0.), [0., 0.]

    def place(self, x, y, yaw):
        data, turn = self.world.data, (math.cos(yaw / 2), 0., 0., math.sin(yaw / 2))
        data.qpos[self.root:self.root + 7] = x, y, .0005, *turn
        data.qpos[self.duck_root:self.duck_root + 7] = x, y, SEAT_HEIGHT + .0005, *turn
        data.qpos[self.duck_joints] = driving_pose()
        self.servos.reset(data.qpos)
        self.feet = FootDriver()
        self.waiting = [driving_pose()[self.order]] * self.setup.delay
        self.target = self.waiting[0]
        self.wanted, self.head, self.duty = (0., 0.), (0., 0., 0., 0.), [0., 0.]

    def control(self):
        """Every 20 ms: the robot's software moves the feet."""
        self.target = self.feet.targets(*self.wanted, self.head)[self.order]

    def physics(self):
        """Every 5 ms: servos, pedal sensors and the kart's own controller."""
        data = self.world.data
        self.waiting.append(self.target)
        self.servos.q_target[:] = self.waiting.pop(0)
        self.servos.update()
        for side, (motor, dof) in enumerate(self.wheels):
            goal = pedal_to_duty(self.pedal_angle(side) / self.full[side]) if self.world.learned else 0.
            self.duty[side] += np.clip(goal - self.duty[side], -PHYSICS_DT / .1, PHYSICS_DT / .3)
            data.ctrl[motor] = self.setup.motors[side].torque(self.duty[side], data.qvel[dof])

    def pedal_angle(self, side):
        return float(self.world.data.qpos[self.pedals[side]])

    @property
    def pose(self):
        rotation = self.world.data.xmat[self.body].reshape(3, 3)
        return np.array([*self.world.data.xpos[self.body][:2], math.atan2(rotation[1, 0], rotation[0, 0])])

    @property
    def speed(self):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.world.model, self.world.data, mujoco.mjtObj.mjOBJ_BODY, self.body, velocity, 1)
        return float(velocity[3])

    @property
    def yaw_rate(self):
        """The gyro's turn about the vertical."""
        data = self.world.data
        gyro = data.sensordata[self.gyro.adr[0]:self.gyro.adr[0] + 3]
        return float((data.site_xmat[self.imu].reshape(3, 3) @ gyro)[2])

    @property
    def slip(self):
        """How far the duck has moved in its seat, in m."""
        data = self.world.data
        local = data.xmat[self.body].reshape(3, 3).T @ (data.xpos[self.trunk] - data.xpos[self.body])
        return local - (0., 0., SEAT_HEIGHT)

    @property
    def upright(self):
        return self.world.data.xmat[self.trunk][8] > .8 and self.world.data.xmat[self.body][8] > .8


def pedal_to_duty(pressed, dead=.12, full=.95):
    """The same curve as in the kart's firmware."""
    return float(np.clip((pressed - dead) / (full - dead), 0., 1.))


class World:
    def __init__(self, setups=None, lines=(), line_width=.024, floor=(.72, .66, .58), size=(640, 480), looks=True, learn=True):
        setups = setups or [KartSetup()]
        spec = mujoco.MjSpec()
        spec.option.timestep = PHYSICS_DT
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.iterations, spec.option.ls_iterations = 30, 50
        spec.visual.global_.offwidth, spec.visual.global_.offheight = size
        spec.visual.quality.offsamples = 0
        spec.visual.map.znear, spec.stat.extent, spec.stat.center = .01, 1., (0., 0., .1)
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = (.45,) * 3, (.45 - .1 * looks,) * 3
        spec.visual.quality.shadowsize, spec.visual.map.shadowclip = 4096, 4.
        spec.visual.headlight.specular = (0.,) * 3
        spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(8, 8, .1), rgba=(*floor, 1.),
                                friction=(.8, .005, .0001))
        light = spec.worldbody.add_light(pos=(0, 0, 3), dir=(.2, .1, -1), diffuse=(.4 + .2 * looks,) * 3, specular=(0,) * 3)
        light.type, light.castshadow = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, looks
        for line, colour in zip(lines, LINES):
            for a, b in zip(line, np.roll(line, -1, axis=0)):
                middle, step = (a + b) / 2, b - a
                angle = math.atan2(step[1], step[0]) / 2
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0, rgba=colour,
                                        size=(np.linalg.norm(step) / 2 + .002, line_width / 2, .0002),
                                        pos=(*middle, .0002), quat=(math.cos(angle), 0, 0, math.sin(angle)))
        duck = duck_spec(looks)
        self.servo_names = [a.name for a in duck.actuators if not a.target.startswith("passive_")]
        for index, setup in enumerate(setups):
            for part in (kart_spec(setup, PLATE, PAINTS[index % 2] if looks else None), duck if index == 0 else duck_spec(looks)):
                spec.attach(part, prefix=f"{index}/", frame=spec.worldbody.add_frame())
            add_strap(spec, f"{index}/")
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.karts = [Kart(self, f"{index}/", setup) for index, setup in enumerate(setups)]
        self.time, self.learned = 0., False
        if learn:
            self.learn_pedals()

    def learn_pedals(self):
        """What the kart's button does: with the motors off, note how far this duck pushes each pedal."""
        self.start([(0., 2. * i, 0.) for i in range(len(self.karts))])
        for kart in self.karts:
            kart.wanted = 1., 1.
        for _ in range(60):
            self.step()
        for kart in self.karts:
            kart.full = [kart.pedal_angle(side) for side in (0, 1)]
        self.learned = True

    def start(self, poses):
        mujoco.mj_resetData(self.model, self.data)
        for kart, pose in zip(self.karts, poses):
            kart.place(*pose)
        mujoco.mj_forward(self.model, self.data)
        self.time = 0.

    def step(self):
        """One 20 ms control period."""
        for kart in self.karts:
            kart.control()
        for _ in range(CONTROL_STEPS):
            for kart in self.karts:
                kart.physics()
            mujoco.mj_step(self.model, self.data)
        self.time += CONTROL_STEPS * PHYSICS_DT

    def touching(self):
        """Pairs of karts, ducks included, that touch each other."""
        found = set()
        for contact in self.data.contact[:self.data.ncon]:
            owners = [next((i for i, kart in enumerate(self.karts) if int(g) in kart.own_geoms), None) for g in contact.geom]
            if None not in owners and owners[0] != owners[1]:
                found.add(tuple(sorted(owners)))
        return found
