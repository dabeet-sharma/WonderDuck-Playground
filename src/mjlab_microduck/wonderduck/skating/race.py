"""Races between up to four WonderDucks on skates, in one simulation."""

from collections import deque
from dataclasses import dataclass, field, replace
import math

import numpy as np

from .gait import GaitCfg
from .policy import make_skater
from .racer import Racer, RacerCfg, Rival
from .rink import CONTROL_DT, Conditions, Rink
from .track import Oval


@dataclass
class RaceCfg:
    laps: int = 2
    seconds: float = 120.          # Time limit.
    track: Oval = field(default_factory=Oval)
    row_gap: float = .42           # Starting grid: rows of two.
    column_offset: float = .17
    # Where a duck believes everybody is: an overhead camera or something like it.
    position_noise: float = .01
    heading_noise: float = .02
    position_delay: float = .1


def grid(cfg, place):
    """Starting pose of the duck in ``place`` (0 is pole position, on the inside)."""
    row, column = divmod(place, 2)
    return cfg.track.point(-.15 - row * cfg.row_gap - column * cfg.row_gap / 2,
                           cfg.column_offset * (1 - 2 * column))


def draw_places(seed, count):
    """Grid places drawn by lot, the same ones for the test and the video of a seed."""
    return np.random.default_rng(seed + 900_000).permutation(count).tolist()


class PositionFeed:
    """Late, noisy positions of all ducks, with speeds worked out from them."""

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.waiting = deque(maxlen=round(cfg.position_delay / CONTROL_DT) + 1)
        self.speeds = None

    def update(self, poses, progress):
        noise = self.rng.normal(0, 1., (len(poses), 3)) * (
            self.cfg.position_noise, self.cfg.position_noise, self.cfg.heading_noise)
        seen = np.asarray(poses) + noise
        self.waiting.append((seen, np.array(progress)))
        old, new = self.waiting[0], self.waiting[-1]
        elapsed = max(len(self.waiting) - 1, 1) * CONTROL_DT
        raw = (new[1] - old[1]) / elapsed
        self.speeds = raw if self.speeds is None else self.speeds + .1 * (raw - self.speeds)
        return old[0], self.speeds


def race(rink, seed, cfg=None, gaits=None, racers=None, *, places=None, conditions=None, on_step=None):
    """Run one race. ``places[i]`` is the grid place of duck ``i``.

    ``gaits`` holds a ``GaitCfg`` or the path of a trained policy for each duck.
    """
    cfg = cfg or RaceCfg()
    rng = np.random.default_rng(seed)
    count, track = rink.ducks, cfg.track
    gaits = gaits or [GaitCfg()] * count
    racer_cfgs = racers or [RacerCfg()] * count
    places = list(range(count)) if places is None else list(places)
    conditions = conditions or [Conditions.random(rng) for _ in range(count)]
    starts = [grid(cfg, place) for place in places]
    rink.reset(starts, conditions, rng)
    home = rink.home.reshape(count, 14)
    skaters, brains = [make_skater(gait, home[i]) for i, gait in enumerate(gaits)], []
    for skater, racer_cfg, start in zip(skaters, racer_cfgs, starts):
        skater.reset(rng.uniform(0, 2 * math.pi))
        brains.append(Racer(track, racer_cfg))
        brains[-1].reset(track.locate(start[:2])[1])
    feed = PositionFeed(cfg, rng)

    s = [track.locate(start[:2])[0] for start in starts]
    progress = np.array([track.gap(0., value) for value in s])  # Metres past the start line.
    finish = np.full(count, np.nan)
    out = [None] * count                                        # Why a duck retired.
    out_time = np.full(count, np.nan)
    order = list(np.argsort(-progress))
    passes, contacts, last_touch = [], 0, {}
    time = 0.
    for tick in range(int(cfg.seconds / CONTROL_DT)):
        time = tick * CONTROL_DT
        poses, speeds = feed.update([rink.pose(i) for i in range(count)], progress)
        located = [track.locate(pose[:2]) for pose in poses]
        targets = home.copy()
        for i in range(count):
            senses = rink.senses(i)
            if out[i] == "fell":
                continue  # Lies still; the others have to go around it.
            rivals = [Rival(*located[j], speeds[j], out[j] == "fell") for j in range(count) if j != i]
            push, turn = brains[i].act(poses[i], speeds[i], rivals)
            if time < 1.:
                push = turn = 0.  # Ready, steady...
            if out[i] or not np.isnan(finish[i]):
                push = 0.
            targets[i] = skaters[i].step(*senses, push, turn)
        rink.step(targets)

        for i in range(count):
            now, offset = track.locate(rink.pose(i)[:2])
            progress[i] += track.gap(s[i], now)
            s[i] = now
            if np.isnan(finish[i]) and out[i] is None:
                if progress[i] >= cfg.laps * track.length:
                    finish[i] = time
                elif rink.fallen(i):
                    out[i] = "fell"
                elif abs(offset) > track.half_width:
                    out[i] = "left the track"
                if out[i]:
                    out_time[i] = time
        for pair in rink.touching():  # Rubbing along counts once.
            contacts += time - last_touch.get(pair, -math.inf) > 1.
            last_touch[pair] = time
        racing = [i for i in range(count) if out[i] is None]
        new_order = sorted(racing, key=lambda i: -progress[i])
        for a, i in enumerate(new_order):
            for j in new_order[a + 1:]:
                if (i in order and j in order and order.index(i) > order.index(j)
                        and np.isnan(finish[i]) and progress[i] - progress[j] > .1):
                    passes.append((round(time, 2), i, j))
                    order.remove(i)
                    order.insert(order.index(j), i)
        order = [i for i in order if out[i] is None]
        if on_step:
            on_step(rink, dict(time=time, progress=progress.copy(), finish=finish.copy(),
                               out=list(out), modes=[brain.mode for brain in brains]))
        if all(out[i] or not np.isnan(finish[i]) for i in range(count)):
            break
    # Finishers by time, then the rest by distance.
    ranking = sorted(range(count), key=lambda i: (np.isnan(finish[i]), finish[i] if
                                                  not np.isnan(finish[i]) else -progress[i]))
    return dict(
        seed=seed, places=places, ranking=ranking, seconds=round(time, 2),
        finish=[None if np.isnan(t) else round(float(t), 2) for t in finish],
        out=out, out_time=[None if np.isnan(t) else round(float(t), 2) for t in out_time],
        metres=[round(float(p), 2) for p in progress],
        contacts=contacts, passes=passes)
