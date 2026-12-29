"""The moonwalk task: glide backward while the feet move as in a forward walk.

Built on the running task: same senses, same motors, same differences between robots.
The policy is paid for the speed it is asked for, for matching the drawing in
``motion.py``, and for never lifting a foot off the floor.
"""

import json
from pathlib import Path

import numpy as np
import torch

from ..running.fastsim import CONTROL_DT
from ..running.task import HEAD, HIPS, RunningTask, world_down, yaw_of
from .motion import LEAN, PERIOD, SOLE, Legs, corrected, feet, poses, soles

WAVES = Path(__file__).with_name("waves.json")
TOP_SPEED, SLOWEST = .13, .05  # Backward, m/s. Beyond this the ankles run out of travel.
LEGS = [2, 3, 4, 11, 12, 13]  # Hip, knee and ankle, the joints that swing the legs.
BEAT = [55, 56]  # Two head command inputs, always 0 for the real policy.
RATES = np.array([.5, .75, 1., 1.25, 1.5])  # How fast the drawing may be followed.
CLEAR = .003  # A foot whose lowest end is higher than this is off the floor, metres.


def load_waves():
    """The corrections to the drawing that ``search.py`` found."""
    return np.array(json.loads(WAVES.read_text())["waves"])


class MoonwalkTask(RunningTask):
    def __init__(self, count, *, partway=.5, slip_cost=2., lift_cost=1., guided=False, teacher=None, waves=True,
                 slippery=0., **settings):
        self.slippery = slippery  # Share of robots that get a floor with little grip.
        self.slip_cost, self.lift_cost = slip_cost, lift_cost
        self.partway = partway  # Share of attempts that start in the middle of a step.
        # A guided policy is told the beat and only corrects the drawing. The robot can't do that,
        # so it is just a teacher for the real policy.
        self.guided, self.teacher, self.seen = guided, teacher, None
        self.waves = load_waves() if waves else np.zeros((5, 5))
        self.legs = None
        self.phase, self.settling = np.zeros(count), np.zeros(count, int)
        self.toes, self.heels = np.zeros((count, 2, 3)), np.zeros((count, 2, 3))
        self.recent = {}
        super().__init__(count, top_speed=TOP_SPEED, **settings)

    def restart(self, ids):
        super().restart(ids)
        if not len(ids):
            return
        pool, rng = self.pool, self.rng
        if self.legs is None:
            self.legs = Legs(pool.model)
            self.drawn = corrected(poses(self.legs, pool.home, pool.limits, .1), self.waves)
        slick = rng.uniform(size=len(ids)) < self.slippery
        if slick.any():
            self.parameters[ids[slick], 3] = rng.uniform(.3, .5, int(slick.sum()))
            pool.reset(ids[slick], pool.qpos[ids[slick]], pool.qvel[ids[slick]], self.parameters[ids[slick]])
        self.phase[ids] = rng.integers(0, 2, len(ids)) / 2 + .25
        self.settling[ids] = 0
        some = ids[rng.uniform(size=len(ids)) < self.partway]
        if len(some):
            n = len(some)
            frame = rng.integers(0, len(self.drawn), n)
            qpos, qvel = pool.qpos[some].copy(), np.zeros((n, 20))
            qpos[:, 7:] = np.clip(self.drawn[frame] + rng.uniform(-.05, .05, (n, 14)), *pool.limits.T)
            toes, heels, _ = self.legs(qpos[:, 7:])
            qpos[:, 2] = .002 - np.minimum(toes[..., 2], heels[..., 2]).min(1)
            yaw = yaw_of(qpos[:, 3:7])
            qvel[:, 0], qvel[:, 1] = -.1 * np.cos(yaw), -.1 * np.sin(yaw)
            pool.reset(some, qpos, qvel, self.parameters[some])
            self.phase[some] = frame / len(self.drawn)
            self.action[some] = self.before[some] = qpos[:, 7:] - pool.home
            self.forward[some] = -.1
            self.request[some, 0] = self.command[some, 0] = -.1
            self.next_command[some] = rng.integers(60, 200, n)
            self.down[some] = world_down(qpos[:, 3:7])
        self.toes[ids], self.heels[ids] = (part[ids] for part in soles(self.legs, self.pool.qpos))

    def _new_commands(self, ids):
        rng, n = self.rng, len(ids)
        speed = np.where(rng.uniform(size=n) < .4, self.top_speed, rng.uniform(SLOWEST, self.top_speed, n))
        turn = np.where(rng.uniform(size=n) < .5, 0, rng.uniform(-.5, .5, n))
        stop = rng.uniform(size=n) < .12
        starting = (self.request[ids, 0] == 0) & ~stop
        self.settling[ids[starting]] = 25  # For half a second, either foot may go first.
        self.request[ids] = np.column_stack([-speed, np.zeros(n), turn]) * ~stop[:, None]
        self.next_command[ids] = self.age[ids] + np.where(stop, 75, rng.integers(120, 300, n))

    def observe(self):
        actor, critic = super().observe()
        ahead, up = feet(self.phase, np.abs(self.command[:, 0]))
        around = 2 * np.pi * self.phase
        more = np.column_stack([np.sin(around), np.cos(around), ahead * 30, up * 2, self.settling / 25,
                                self.toes[..., 2] * 40, self.heels[..., 2] * 40])
        self.seen = actor
        return self._with_beat(actor) if self.guided else actor, np.concatenate([critic, more], 1).astype(np.float32)

    def _with_beat(self, actor):
        actor = actor.copy()
        actor[:, BEAT] = np.column_stack([np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)])
        return actor

    def _guide(self):
        moving = self.request[:, 0] < 0
        guide = (self._drawn(.08 / PERIOD) - self.pool.home) * moving[:, None]
        # Tipping forward: press the toes down.
        down = world_down(self.pool.qpos[:, 3:7])
        press = 1.6 * (down[:, 0] - LEAN * moving) + .12 * self.pool.qvel[:, 4]
        guide[:, 4] += press
        guide[:, 13] -= press
        return guide

    def _mismatch(self, phase, ahead, up, speed):
        want_ahead, want_up = feet(phase, speed)
        return np.square((ahead - want_ahead) / .015).sum(-1) + np.square((up - want_up) / .15).sum(-1)

    def _drawn(self, early=0.):
        return self.drawn[np.round((self.phase + early) * len(self.drawn)).astype(int) % len(self.drawn)]

    def example(self):
        """What the teacher would do now."""
        with torch.no_grad():
            correction = self.teacher(torch.from_numpy(self._with_beat(self.seen))).numpy()
        return self._guide() + correction, np.ones(self.count, bool)

    def _rewards(self, action, velocity, down):
        pool, extra, n = self.pool, self.pool.extra, self.count
        moving = self.request[:, 0] < 0
        want, turn = self.command[:, 0], self.command[:, 2]
        smooth = CONTROL_DT / .35  # One step of one foot.
        self.turning += smooth * (pool.qvel[:, 5] - self.turning)
        self.forward += smooth * (velocity[:, 0] - self.forward)
        before = self.toes
        self.toes, self.heels = (np.nan_to_num(part) for part in soles(self.legs, self.pool.qpos))
        yaw = yaw_of(pool.qpos[:, 3:7])
        heading = np.stack([np.cos(yaw), np.sin(yaw)], 1)
        ahead = np.einsum("nfi,ni->nf", self.toes[..., :2] - pool.qpos[:, None, :2], heading)
        self.ahead = ahead
        up = np.arcsin(np.clip((self.heels[..., 2] - self.toes[..., 2]) / SOLE, -1, 1))
        # Follow the drawing at the speed that fits the duck best; hurrying or dawdling costs a little.
        speed = np.abs(want)
        options = (self.phase[:, None] + RATES * CONTROL_DT / PERIOD) % 1
        if self.guided:
            options = options[:, 2:3]
        misses = np.stack([self._mismatch(options[:, k], ahead, up, speed) for k in range(options.shape[1])], 1)
        if not self.guided:
            misses += 1.5 * (RATES - 1) ** 2
        best = misses.argmin(1)
        self.phase = np.where(moving, options[np.arange(n), best], self.phase)
        other = (self.phase + .5) % 1
        swap = (self.settling > 0) & (not self.guided)
        swap &= self._mismatch(other, ahead, up, speed) < self._mismatch(self.phase, ahead, up, speed)
        self.phase = np.where(swap, other, self.phase)
        self.settling = np.maximum(self.settling - moving, 0)
        miss = self._mismatch(self.phase, ahead, up, speed)
        want_up = feet(self.phase, speed)[1]
        raised = np.where(want_up > .15, np.clip(up / np.maximum(want_up, .15), -.5, 1), 0).max(1)
        pushing = np.stack([self.phase < .5, self.phase >= .5], 1)
        toe_speed = np.linalg.norm(self.toes[..., :2] - before[..., :2], axis=2) / CONTROL_DT
        lowest = np.minimum(self.toes[..., 2], self.heels[..., 2])
        off = np.clip(lowest - .001, 0, .02)
        touching = extra[:, :2] > .1
        gone = (lowest > CLEAR) & ~touching
        # The foot that carries more weight grips, so that has to be the one on its toes.
        load = (extra[:, :2] * pushing).sum(1) / np.maximum(extra[:, :2].sum(1), 1.)
        gliding = np.clip(self.forward / np.minimum(want, -SLOWEST), 0, 1) * moving  # Good looks only count on the move.
        joints = pool.qpos[:, 7:] - pool.home
        bell = lambda x, width: np.exp(-np.square(x / width))
        change = np.square(action - self.before).sum(1)
        limit, k = pool.limits, self.tidiness
        target = pool.home + action
        beyond = np.clip(limit[:, 0] - target, 0, 6).sum(1) + np.clip(target - limit[:, 1], 0, 6).sum(1)
        self._remember(moving & (self.age > 60), velocity, lowest, gone, toe_speed, pushing, up, miss, load)
        return dict(
            alive=np.where(moving, .2, 1.),
            speed=2. * bell(self.forward - want, .05),
            progress=5. * np.clip(self.forward / np.minimum(want, -SLOWEST), -1, 1) * moving,
            off_speed=-10. * np.minimum(np.abs(self.forward - want), .15),
            off_course=-5. * np.minimum(np.abs(self.turning - turn), 1.5),
            sideways=.5 * bell(velocity[:, 1], .1),
            turning=2.5 * bell(self.turning - turn, .2),
            upright=1. * bell(np.hypot(down[:, 0] - LEAN * moving, down[:, 1]), .25),
            drawing=6. * np.exp(-miss / 7) * gliding - .12 * np.minimum(miss, 25) * moving,
            heel=5. * raised * gliding,
            load=8. * (np.clip(load, .2, .85) - .5) * moving,
            legs=2. * np.exp(-np.square(pool.qpos[:, 7:] - self._drawn())[:, LEGS].sum(1) / .6) * gliding,
            off_floor=-self.lift_cost * (150. * off + 1. * gone).sum(1),
            # The flat foot glides evenly, at twice the duck's speed, instead of darting back.
            darting=-25. * (np.clip(toe_speed - 2.2 * speed[:, None] - .06, 0, .6) * ~pushing).sum(1) * moving,
            late=-3. / .015 * (np.minimum(np.abs(ahead - feet(self.phase, speed)[0]), .04) * ~pushing).sum(1) * moving,
            toes_up=-6. * np.clip(-up - .05, 0, .6).sum(1),
            # The toes that push stay where they are; the other foot slides.
            slipping=-self.slip_cost * 4. * (np.minimum(toe_speed, .5) * pushing).sum(1) * moving,
            smooth=-.03 * k * np.minimum(change, 30),
            limits=-.1 * k * beyond,
            wobble=-.03 * np.square(pool.qvel[:, 3:5]).sum(1).clip(0, 60),
            bounce=-10. * np.square(pool.qvel[:, 2]).clip(0, .2),
            head=-.5 * k * np.square(joints[:, HEAD]).sum(1),
            hips=-1. * np.square(joints[:, HIPS]).sum(1),
            landing=-.02 * np.clip(extra[:, :2] - 12, 0, 100).sum(1),
            power=-.02 * k * extra[:, 7],
            touching=-.5 * np.minimum(extra[:, 6], 2),
            still=~moving * (-1. * np.square(joints).sum(1).clip(0, 1.5)
                             - .003 * np.square(pool.qvel[:, 6:]).sum(1).clip(0, 300)),
        )

    def _remember(self, going, velocity, lowest, gone, toe_speed, pushing, up, miss, load):
        if not going.any():
            return
        now = dict(share_of_speed=velocity[going, 0].mean() / self.command[going, 0].mean(), hops=gone[going].any(1).mean(),
                   lift_mm=1000 * lowest[going].clip(0).max(1).mean(),
                   dart=np.clip(toe_speed * ~pushing - .35, 0, 2)[going].sum(1).mean(),
                   push_slip=(toe_speed * pushing)[going].sum(1).mean(),
                   slide=(toe_speed * ~pushing)[going].sum(1).mean(),
                   on_toes=load[going].mean(), heel_up=np.degrees((up * pushing)[going].sum(1).mean()),
                   miss=np.minimum(miss[going], 50).mean())
        for name, value in now.items():
            self.recent[name] = .99 * self.recent.get(name, value) + .01 * value

    def step(self, action):
        if self.guided:
            action = self._guide() + action
        reward, fell, ended, info = super().step(action)
        info["tracked"] = self.recent
        return reward, fell, ended, info
