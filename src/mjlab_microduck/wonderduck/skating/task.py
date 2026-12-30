"""The skating task for training on an ordinary processor: what the policy sees and is paid for.

The policy is given a forward speed and a turn rate, as in walking. The written gait in
``gait.py`` acts as its teacher: the policy first copies it, then practises on its own.
"""

import numpy as np

from ..running.fastsim import CONTROL_DT, RobotPool
from ..running.task import small_rotation, world_down, yaw_of
from .gait import JOINTS, Skaters
from .policy import COMMAND_FILTER, TOP_SPEED, TOP_TURN
from .rink import WHEEL_DRAG
from .skates import SkateCfg, add_skates, wheel_names

EPISODE = round(14 / CONTROL_DT)
MAX_SIDEWAYS = .7            # Speed times turn rate that is asked for at most, m/s^2.
# What the written gait reaches at full push and full turn, to translate commands for it.
GAIT_SPEED, GAIT_TURN = .7, 1.4
WHEEL_GEOMS = tuple(name.replace("passive_", "") + "_collision" for name in wheel_names())
HEAD = slice(5, 9)


def put_on_skates(spec):
    """Add the skates and extend the home pose by the four wheels."""
    home = np.array(spec.key("home").qpos)
    add_skates(spec)
    for key in list(spec.keys):
        spec.delete(key)
    model = spec.copy().compile()
    qpos = np.zeros(model.nq)
    qpos[:7] = home[:7]
    qpos[2] += SkateCfg().sole_height
    qpos[[model.joint(name).qposadr[0] for name in JOINTS]] = home[7:]
    spec.add_key(name="home", qpos=qpos)


def skating_pool(count):
    return RobotPool(count, "full", change=put_on_skates,
                     feet=("left_front_wheel_collision", "right_front_wheel_collision"))


class SkatingTask:
    def __init__(self, count, *, seed=0, push=.2, tidiness=1., follow=0., gait=None):
        self.rng = np.random.default_rng(seed)
        self.pool = pool = skating_pool(count)
        assert pool.joint_names == JOINTS
        model = pool.model
        self.servo_q = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        self.servo_v = np.array([model.joint(name).dofadr[0] for name in JOINTS])
        self.wheel_v = np.array([model.joint(name).dofadr[0] for name in wheel_names()])
        self.home = pool.home_qpos[self.servo_q].copy()
        self.count, self.push, self.tidiness, self.follow = count, push, tidiness, follow
        n = count
        self.teacher = Skaters(n, gait)
        self.beat = None  # Finds the stroke's phase from the hips, see learn_the_beat.
        self.request, self.command = np.zeros((n, 3)), np.zeros((n, 3))
        self.action, self.before, self.taught = (np.zeros((n, 14)) for _ in range(3))
        self.joint_velocity = np.zeros((n, 14))
        self.gyro, self.down = np.zeros((n, 3)), np.zeros((n, 3))
        self.parameters, self.drag = np.zeros((n, 11)), np.zeros(n)
        self.encoder_offset, self.crooked = np.zeros((n, 14)), np.zeros((n, 3, 3))
        self.late = np.zeros(n, bool)
        self.age, self.next_command, self.next_push = (np.zeros(n, int) for _ in range(3))
        self.turning, self.forward = np.zeros(n), np.zeros(n)
        self.restart(np.arange(n))
        self.age[:] = self.rng.integers(0, EPISODE, n)

    def restart(self, ids):
        rng, n, pool = self.rng, len(ids), self.pool
        if not n:
            return
        u = rng.uniform
        self.parameters[ids] = np.column_stack([
            rng.integers(3, 7, n), u(7., 8.2, n), u(.9, 1.1, n), u(.6, 1.1, n), u(.95, 1.05, n),
            u(-.004, .004, (n, 3)), u(-.004, .004, (n, 3))])
        self.drag[ids] = u(*WHEEL_DRAG, n)
        qpos = np.tile(pool.home_qpos, (n, 1))
        qpos[:, 2] += u(0, .003, n)
        roll, pitch, yaw = u(-.03, .03, n), u(-.03, .03, n), u(-np.pi, np.pi, n)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        qpos[:, 3:7] = np.stack([c, c * roll / 2 - s * pitch / 2, s * roll / 2 + c * pitch / 2, s], 1)
        qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        qpos[:, self.servo_q] += u(-.04, .04, (n, 14))
        # Most start already rolling, so that gliding is learned along with pushing off.
        speed = u(0., .6, n) * (u(size=n) < .7)
        qvel = np.zeros((n, pool.model.nv))
        qvel[:, 0], qvel[:, 1] = speed * np.cos(yaw), speed * np.sin(yaw)
        qvel[:, self.wheel_v] = (speed / SkateCfg().wheel_radius)[:, None]
        pool.reset(ids, qpos, qvel, self.parameters[ids])
        pool.set_geom_friction(ids, WHEEL_GEOMS, self.parameters[ids, 3])
        nothing = np.zeros(n)
        for name in wheel_names():
            pool.set_spring(ids, name, nothing, nothing, self.drag[ids])
        for value in (self.request, self.command, self.action, self.before, self.taught,
                      self.joint_velocity, self.turning, self.age):
            value[ids] = 0
        self.forward[ids] = speed
        self.teacher.reset(ids, u(0, 2 * np.pi, n))
        self.encoder_offset[ids] = u(-.01, .01, (n, 14))
        self.crooked[ids] = small_rotation(rng, n, 2)
        self.late[ids] = u(size=n) < .5
        self.gyro[ids], self.down[ids] = 0, world_down(qpos[:, 3:7])
        self.next_command[ids] = 0
        self.next_push[ids] = rng.integers(100, 300, n)
        self._new_commands(ids)
        self.command[ids] = self.request[ids] * (speed > .1)[:, None]

    def learn_the_beat(self, seconds=8.):
        """Let the written gait skate, and fit how its phase shows in the hips.

        A policy that skates by itself drifts away from the gait's own clock. With this,
        the gait can say what to do next in the stroke that the policy is making.
        """
        self.restart(np.arange(self.count))
        shapes, phases = [], []
        for step in range(round(seconds / CONTROL_DT)):
            self.observe()
            if step * CONTROL_DT > 2.:
                pushing = self.teacher.push > .5
                shapes.append(self._hips()[pushing])
                phases.append(self.teacher.phase[pushing])
            _, fell, ended, _ = self.step(self.taught + self.rng.normal(0, .05, (self.count, 14)))
            self.restart(np.flatnonzero(fell | ended))
        phase, shape = np.concatenate(phases), np.concatenate(shapes)
        self.beat = np.linalg.lstsq(shape, np.stack([np.cos(phase), np.sin(phase)], 1), rcond=None)[0]
        found = shape @ self.beat
        error = np.angle(np.exp(1j * (np.arctan2(found[:, 1], found[:, 0]) - phase)))
        self.restart(np.arange(self.count))
        return float(np.sqrt(np.mean(error**2)))

    def _hips(self):
        """Spread and toe-out of the legs, and how fast they change."""
        q, v = self.pool.qpos[:, self.servo_q], self.pool.qvel[:, self.servo_v]
        return np.stack([q[:, 1] - q[:, 10], q[:, 9] - q[:, 0], (v[:, 1] - v[:, 10]) / 20,
                         (v[:, 9] - v[:, 0]) / 20, np.ones(self.count)], 1)

    def follow_the_beat(self, ids):
        """Set the written gait to the phase of the stroke that robots ``ids`` are making."""
        found = self._hips()[ids] @ self.beat
        clear = np.clip(np.linalg.norm(found, axis=1), 0, 1)  # Hardly moving legs say little.
        off = np.angle(np.exp(1j * (np.arctan2(found[:, 1], found[:, 0]) - self.teacher.phase[ids])))
        self.teacher.phase[ids] += .3 * clear * off * (self.teacher.push[ids] > .1)

    def _new_commands(self, ids):
        rng, n = self.rng, len(ids)
        speed = np.where(rng.uniform(size=n) < .12, 0., rng.uniform(.2, TOP_SPEED, n))
        speed = np.where(rng.uniform(size=n) < .25, TOP_SPEED, speed)  # Flat out, as in a race.
        turn = rng.uniform(-TOP_TURN, TOP_TURN, n) * (rng.uniform(size=n) < .7)
        limit = MAX_SIDEWAYS / np.maximum(speed, .05)
        self.request[ids] = np.stack([speed, np.zeros(n), np.clip(turn, -limit, limit)], 1)
        self.next_command[ids] = self.age[ids] + rng.integers(150, 400, n)

    def observe(self):
        """Return the policy's 61 noisy values and the critic's exact ones. Also asks the teacher."""
        pool, rng, n = self.pool, self.rng, self.count
        gyro, down = pool.qvel[:, 3:6], world_down(pool.qpos[:, 3:7])
        joints = pool.qpos[:, self.servo_q]
        velocity = pool.qvel[:, self.servo_v]
        taught = self.teacher.step(gyro, down, joints, self.command[:, 0] / GAIT_SPEED,
                                   self.command[:, 2] / GAIT_TURN)
        self.taught = np.clip(taught, *pool.limits.T) - self.home
        seen_gyro = np.where(self.late[:, None], self.gyro, gyro)
        seen_down = np.where(self.late[:, None], self.down, down)
        self.gyro, self.down = gyro.copy(), down
        noise = lambda size, width: rng.uniform(-size, size, (n, width))
        turn = lambda v: np.einsum("nij,nj->ni", self.crooked, v)
        actor = np.concatenate([
            turn(seen_gyro) + noise(.06, 3), turn(seen_down) + noise(.03, 3),
            joints - self.home + self.encoder_offset + noise(.01, 14), self.joint_velocity + noise(.25, 14),
            self.action, self.command, np.zeros((n, 10))], 1)
        self.joint_velocity = velocity.copy()  # The servos report speed one step late.
        p, phase = self.parameters, self.teacher.phase
        critic = np.concatenate([
            gyro, down, joints - self.home, velocity * .1, self.action, self.command, self.request,
            self._body_velocity(), pool.qpos[:, 2:3] * 10, pool.qvel[:, self.wheel_v] * .02,
            pool.extra[:, :2] * .1, self.turning[:, None], self.forward[:, None],
            p[:, :1] - 4.5, p[:, 1:2] - 7.5, p[:, 3:4], self.drag[:, None] * 2000,
            np.sin(phase)[:, None], np.cos(phase)[:, None], self.taught], 1)
        return actor.astype(np.float32), critic.astype(np.float32)

    def _body_velocity(self):
        yaw = yaw_of(self.pool.qpos[:, 3:7])
        vx, vy, vz = self.pool.qvel[:, :3].T
        c, s = np.cos(yaw), np.sin(yaw)
        return np.stack([c * vx + s * vy, c * vy - s * vx, vz], 1)

    def step(self, action):
        pool = self.pool
        self.age += 1
        push = np.flatnonzero(self.age >= self.next_push)
        if len(push) and self.push:  # A bump, as from another duck in a race.
            pool.qvel[push, :2] += self.rng.uniform(-self.push, self.push, (len(push), 2))
            pool.qvel[push, 5] += self.rng.uniform(-2 * self.push, 2 * self.push, len(push))
            self.next_push[push] = self.age[push] + self.rng.integers(100, 300, len(push))
        # The robot's software holds every target inside the joint's travel.
        pool.step(np.clip(self.home + action, *pool.limits.T))
        velocity = self._body_velocity()
        broken = ~np.isfinite(pool.qpos).all(1) | ~np.isfinite(pool.qvel).all(1)
        down = world_down(pool.qpos[:, 3:7])
        fell = broken | (down[:, 2] > -.6) | (pool.qpos[:, 2] < .07)
        rewards = self._rewards(action, velocity, down)
        reward = np.nan_to_num(sum(rewards.values())) * CONTROL_DT - 6. * fell
        self.before, self.action = self.action, action.copy()
        ended = self.age >= EPISODE
        due = np.flatnonzero(self.age >= self.next_command)
        if len(due):
            self._new_commands(due)
        self.command += COMMAND_FILTER * (self.request - self.command)
        settled = self.age > 200
        fast = settled & (self.request[:, 0] >= TOP_SPEED)
        tracked = dict(
            flat_out=velocity[fast, 0].mean() if fast.any() else 0.,
            speed_error=np.abs(self.forward - self.command[:, 0])[settled].mean() if settled.any() else 0.,
            turn_error=np.abs(self.turning - self.command[:, 2])[settled].mean() if settled.any() else 0.)
        return reward, fell, ended & ~fell, dict(rewards=rewards, velocity=velocity, fell=fell, tracked=tracked)

    def _rewards(self, action, velocity, down):
        pool, extra, k = self.pool, self.pool.extra, self.tidiness
        want, turn = self.command[:, 0], self.command[:, 2]
        moving = self.request[:, 0] > 0
        smooth = CONTROL_DT / .4  # A stroke takes a third of a second: judge the average.
        self.turning += smooth * (pool.qvel[:, 5] - self.turning)
        self.forward += smooth * (velocity[:, 0] - self.forward)
        joints = pool.qpos[:, self.servo_q] - self.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        limit = pool.limits
        target = self.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        return dict(
            alive=np.full(self.count, 1.),
            speed=2. * bell(self.forward - want, .12 + .2 * want),
            progress=2. * np.clip(self.forward / np.maximum(want, .3), -1, 1) * moving,
            off_speed=-1.5 * np.minimum(np.abs(self.forward - want), 1.5),
            turning=1.5 * bell(self.turning - turn, .35),
            off_course=-1.5 * np.minimum(np.abs(self.turning - turn), 1.5),
            sideways=-1. * np.minimum(np.abs(velocity[:, 1]), 1.),
            upright=.75 * bell(np.hypot(down[:, 0], down[:, 1]), .3),
            wheels_down=-.5 * (extra[:, :2] < .1).sum(1),
            smooth=-.03 * k * np.minimum(np.square(action - self.before).sum(1), 30),
            limits=-.1 * k * beyond,
            wobble=-.02 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60),
            head=-.3 * k * np.square(joints[:, HEAD]).sum(1),
            power=-.02 * k * extra[:, 7],
            touching=-.5 * np.minimum(extra[:, 6], 2),
            follow=-self.follow * np.minimum(np.square(action - self.taught).sum(1), 3.),
        )
