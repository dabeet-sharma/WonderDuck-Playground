"""CPU MuJoCo soccer pitch around the released WonderDuck walking policy."""

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from .. import infer_velocity
from ..fitted_control import policy_calibration
from .planner import BallTracker, SoccerPlanner, gaze, to_robot

WALKING_POLICY = Path(infer_velocity.__file__).parent / "teachers/walking.onnx"
BALL_RADIUS = .035
GOAL_X, GOAL_WIDTH, GOAL_HEIGHT, GOAL_DEPTH = 1.5, .5, .25, .2
POST_RADIUS = .01


@dataclass
class ArenaCfg:
    seconds: float = 60.
    perfect_vision: bool = False
    rolling_resistance: tuple = (.01, .05)  # Rolling coefficient, hard floor to short carpet.
    ball_mass: tuple = (.012, .03)
    # Camera and detector. The field of view follows from the runtime's 1280x960
    # image and 1065 px focal length.
    half_fov: tuple = (math.atan(640 / 1065), math.atan(480 / 1065))
    vision_period: float = .1
    vision_latency: float = .15
    vision_noise: tuple = (.008, .04)       # Metres, and fraction of the distance.
    vision_dropout: float = .1
    # Odometry error between resets of the goal position.
    odometry_scale: float = .05
    yaw_drift_deg_per_s: float = .3


def add_pitch(spec):
    """Add the ball and goal to an uncompiled scene."""
    ball = mujoco.MjSpec.from_file(str(infer_velocity.BALL_XML))
    # The kick task's ball uses condim 3, which has no rolling resistance:
    # it would roll forever. A dribble needs the ball to slow down.
    ball.geom("ball_geom").condim = 6
    spec.attach(ball, prefix="", frame=spec.worldbody.add_frame())
    white = (.95, .95, .95, 1.)
    half, height = GOAL_WIDTH / 2, GOAL_HEIGHT
    for y in (-half, half):
        spec.worldbody.add_geom(
            name=f"goal_post_{'left' if y > 0 else 'right'}", rgba=white,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(POST_RADIUS, height / 2, 0),
            pos=(GOAL_X, y, height / 2))
    spec.worldbody.add_geom(
        name="goal_bar", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(POST_RADIUS, 0, 0),
        fromto=(GOAL_X, -half, height, GOAL_X, half, height), rgba=white)
    net = (.9, .9, .95, .35)
    spec.worldbody.add_geom(
        name="goal_net_back", type=mujoco.mjtGeom.mjGEOM_BOX, rgba=net,
        size=(.003, half, height / 2), pos=(GOAL_X + GOAL_DEPTH, 0, height / 2))
    for y in (-half, half):
        spec.worldbody.add_geom(
            name=f"goal_net_{'left' if y > 0 else 'right'}", rgba=net,
            type=mujoco.mjtGeom.mjGEOM_BOX, size=(GOAL_DEPTH / 2, .003, height / 2),
            pos=(GOAL_X + GOAL_DEPTH / 2, y, height / 2))


class SoccerSimulation(infer_velocity.VelocitySimulation):
    """One robot, one ball and one goal. The goal mouth is at x = GOAL_X."""

    def __init__(self, walking=WALKING_POLICY, collision_profile=None, soccer=None):
        argv = ["velocity", str(walking)]
        if collision_profile:
            argv += ["--collision-profile", collision_profile]
        args = infer_velocity.parse_args(argv, replay=True)
        args.customize_scene = add_pitch
        super().__init__(args)
        self.learned = soccer is not None
        if self.learned:
            # A learned soccer policy replaces the walker and shares its physics.
            self.session = infer_velocity.load_session(soccer)
            self.adapter.validate_policy(self.session, "Soccer")
        calibration = policy_calibration(soccer or walking)
        self.delay_steps = calibration["delay_steps"] if calibration else (0, 0)
        joint = self.model.joint("ball_free")
        self.ball_q, self.ball_v = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.ball_body = self.model.body("ball").id
        self.ball_geom = self.model.geom("ball_geom").id
        self.camera_body = self.model.body("camera").id
        self.ball_inertia_per_kg = (self.model.body_inertia[self.ball_body]
                                    / self.model.body_mass[self.ball_body])

    def place(self, robot_xy, robot_yaw, ball_xy, rolling=.02, mass=.015, delay=None):
        if delay is not None:
            self.adapter.lag = delay  # Physics steps; read again by reset.
        self.reset()
        model, data, root = self.model, self.data, self.root_qpos
        model.body_mass[self.ball_body] = mass
        # From the stored inertia, so attempts cannot affect each other by rounding.
        model.body_inertia[self.ball_body] = self.ball_inertia_per_kg * mass
        mujoco.mj_setConst(model, mujoco.MjData(model))
        # MuJoCo's rolling friction is a length: coefficient times radius.
        model.geom_friction[self.ball_geom, 2] = rolling * BALL_RADIUS
        data.qpos[root:root + 2] = robot_xy
        data.qpos[root + 3:root + 7] = (math.cos(robot_yaw / 2), 0, 0, math.sin(robot_yaw / 2))
        data.qpos[self.ball_q:self.ball_q + 7] = (*ball_xy, BALL_RADIUS, 1, 0, 0, 0)
        data.qvel[:] = 0.
        mujoco.mj_forward(model, data)

    @property
    def robot_pose(self):
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        return np.array([*self.data.qpos[self.root_qpos:self.root_qpos + 2],
                         math.atan2(rotation[1, 0], rotation[0, 0])])

    @property
    def ball_xy(self):
        return self.data.qpos[self.ball_q:self.ball_q + 2].copy()

    @property
    def fallen(self):
        return self.data.xmat[self.trunk].reshape(3, 3)[2, 2] < .5

    def step(self):
        """One 20 ms control period."""
        self.control_step()
        for _ in range(round(infer_velocity.CONTROL_DT / infer_velocity.PHYSICS_DT)):
            self.physics_step()

    def ball_in_view(self, half_fov):
        rotation = self.data.xmat[self.camera_body].reshape(3, 3)
        x, y, z = rotation.T @ (self.data.xpos[self.ball_body] - self.data.xpos[self.camera_body])
        return x > 0 and abs(math.atan2(y, x)) < half_fov[0] and abs(math.atan2(z, x)) < half_fov[1]


class SimulatedSenses:
    """Degrade simulator truth to what the camera and leg odometry could report."""

    def __init__(self, sim, cfg, rng):
        self.sim, self.cfg, self.rng = sim, cfg, rng
        self.previous = sim.robot_pose
        self.pose = self.previous.copy()
        self.scale = 1. + rng.uniform(-cfg.odometry_scale, cfg.odometry_scale)
        self.drift = math.radians(rng.uniform(-1, 1) * cfg.yaw_drift_deg_per_s)
        self.next_image = 0.
        self.pending = []

    def update(self, time):
        """Return the odometry pose and sightings whose processing has finished."""
        cfg, true = self.cfg, self.sim.robot_pose
        if cfg.perfect_vision:
            return true, [(time, to_robot(self.sim.ball_xy, true))]
        moved = to_robot(true[:2], self.previous) * self.scale
        c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
        self.pose[:2] += (c * moved[0] - s * moved[1], s * moved[0] + c * moved[1])
        self.pose[2] += true[2] - self.previous[2] + self.drift * infer_velocity.CONTROL_DT
        self.previous = true
        if time >= self.next_image:
            self.next_image = time + cfg.vision_period
            if self.sim.ball_in_view(cfg.half_fov) and self.rng.random() > cfg.vision_dropout:
                ball = to_robot(self.sim.ball_xy, true)
                sigma = cfg.vision_noise[0] + cfg.vision_noise[1] * np.linalg.norm(ball)
                self.pending.append((time, ball + self.rng.normal(0, sigma, 2)))
        ready = [item for item in self.pending if time - item[0] >= cfg.vision_latency]
        self.pending = [item for item in self.pending if time - item[0] < cfg.vision_latency]
        return self.pose, ready


def random_start(rng):
    """Ball in the half of the pitch away from goal; robot anywhere around it."""
    ball = np.array([rng.uniform(0., .6), rng.uniform(-.5, .5)])
    angle, distance = rng.uniform(-math.pi, math.pi), rng.uniform(.35, .9)
    robot = ball + distance * np.array([math.cos(angle), math.sin(angle)])
    return robot, rng.uniform(-math.pi, math.pi), ball


def play(sim, seed, cfg=None, planner=None, tracker=None, on_step=None):
    """Play one attempt. A goal needs the whole ball over the line, between the posts."""
    cfg = cfg or ArenaCfg()
    rng = np.random.default_rng(seed)
    planner = planner or SoccerPlanner()
    planner.reset()
    robot, yaw, ball = random_start(rng)
    sim.place(robot, yaw, ball, rng.uniform(*cfg.rolling_resistance), rng.uniform(*cfg.ball_mass),
              int(rng.integers(sim.delay_steps[0], sim.delay_steps[1] + 1)))
    senses, tracker = SimulatedSenses(sim, cfg, rng), tracker or BallTracker()
    tracker.reset()
    goal = np.array([GOAL_X + .08, 0.])
    modes = {"search": 0, "align": 0, "dribble": 0}
    outcome, time = "timeout", 0.
    for tick in range(int(cfg.seconds / infer_velocity.CONTROL_DT)):
        time = tick * infer_velocity.CONTROL_DT
        pose, sightings = senses.update(time)
        tracker.add_pose(time, pose)
        for sighting in sightings:
            tracker.add_sighting(*sighting)
        seen = tracker.estimate(time)
        ball_robot = None if seen is None else to_robot(seen, pose)
        sim.set_velocity(planner.command(ball_robot, to_robot(goal, pose)))
        sim.head_offset[1:3] = gaze(ball_robot, time)
        if sim.learned:
            sim.body_command[:] = planner.ball_inputs(ball_robot)
        modes[planner.mode] += 1
        sim.step()
        if on_step:
            on_step(sim, planner, time)
        x, y = sim.ball_xy
        if x > GOAL_X + BALL_RADIUS:
            outcome = "goal" if abs(y) < GOAL_WIDTH / 2 else "wide"
            break
        if sim.fallen:
            outcome = "fall"
            break
    total = max(sum(modes.values()), 1)
    return dict(seed=seed, outcome=outcome, seconds=round(time, 2),
                ball_end=[round(float(v), 3) for v in sim.ball_xy],
                mode_share={name: round(count / total, 3) for name, count in modes.items()})
