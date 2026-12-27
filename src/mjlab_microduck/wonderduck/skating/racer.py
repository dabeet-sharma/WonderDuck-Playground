"""Racecraft: which line to skate, when to pass and when to wait. Depends on numpy only.

Feed in where this duck and the others are; out come a push and a turn command
for ``gait.Skater``. The duck behind is the one that has to avoid contact.
"""

from dataclasses import dataclass
import math

import numpy as np

from .track import Oval


@dataclass
class RacerCfg:
    lookahead: float = .412        # Steer for a point this far along the track...
    lookahead_time: float = .511   # ...plus this many seconds of travel.
    turn_gain: float = 3.02        # Turn rate per radian of heading error.
    full_turn: float = 1.          # Turn rate that a full command gives, in rad/s.
    corner_rate: float = .685      # Take turns no faster than this turn rate allows...
    brake_time: float = .86        # ...and ease off this long before them...
    corner_worth: float = 3.04     # How much a line that is too tight for the speed costs.
    corner_push: float = 1.        # ...but keep stroking: the skates only steer in a stroke.
    edge_margin: float = .17       # Keep the middle of the duck this far from the edge.
    lanes: int = 9                 # Lines to choose from, edge to edge.
    lane_change: float = .25       # Sideways speed of the chosen line, in m/s.
    width: float = .24             # Room that two ducks need side by side, middle to middle.
    length: float = .20            # The same nose to tail.
    down_room: float = 1.5         # Times as much room for a duck that has fallen.
    horizon: float = 2.5           # Look this many seconds ahead for traffic.
    pass_bonus: float = .6         # Worth of getting past, in metres of track.
    commit: float = .06            # Cost of changing one's mind, in metres per lane.
    follow_gap: float = .3         # Ease off when closer than this to a duck in the way.
    glide_time: float = 1.         # There are no brakes, so ease off this much earlier.
    wait_push: float = .45         # Waiting in a turn still takes this much, to keep steering.
    decide_every: float = .1       # Seconds between choices of line.
    effort: float = 1.             # Strongest push it uses.
    aware: bool = True             # False: skate the best line as if alone.


@dataclass
class Rival:
    s: float
    offset: float
    speed: float                   # Along the track.
    down: bool = False             # Fallen over: it lies there and takes more room.


class Racer:
    def __init__(self, track=None, cfg=None):
        self.track, self.cfg = track or Oval(), cfg or RacerCfg()
        limit = self.track.half_width - self.cfg.edge_margin
        self._lanes = np.linspace(-limit, limit, self.cfg.lanes).tolist()
        self.lane_gap = self._lanes[1] - self._lanes[0]
        self.reset()

    def reset(self, offset=0.):
        self.wait = 0.
        self.line = offset         # Where it steers now...
        self.goal = offset         # ...and the line it is moving to.
        self.mode = "race"

    def lanes(self):
        return self._lanes

    def _cost(self, lane, s, offset, speed, rivals, turning):
        """Metres lost on ``lane`` over the horizon, compared with an empty middle line."""
        cfg, track = self.cfg, self.track
        ahead = max(speed, .15) * cfg.horizon
        # The inside is shorter in the turns.
        cost = -turning * max(ahead, 1.) * lane / track.radius
        cost += cfg.commit * abs(lane - self.goal) / self.lane_gap
        # Too fast for the inside of the turn: a wider line keeps the speed.
        ground = speed * (1 - track.curve(s) * offset / track.radius)
        excess = max(0., ground - cfg.corner_rate * (track.radius - lane))
        cost += turning * cfg.corner_worth * excess * cfg.horizon
        if not cfg.aware:
            return cost
        for rival in rivals:
            gap = track.gap(s, rival.s)
            room = cfg.down_room if rival.down else 1.
            width, length = cfg.width * room, cfg.length * room
            beside = abs(gap) < length
            if beside:
                # Never move across, or into, a duck alongside.
                side = math.copysign(1., rival.offset - offset)
                if (rival.offset - lane) * side < width:
                    cost += 3. + (width - (rival.offset - lane) * side)
            elif 0 < gap < ahead + length and abs(rival.offset - lane) < width:
                closing = speed - rival.speed
                wait = max(gap - length, 0) / max(closing, .02)
                if wait < cfg.horizon or gap < cfg.follow_gap:
                    # Stuck behind it: lose the speed difference, and the chance to pass.
                    # A small overlap still ends in a bump, so even that costs a good part.
                    overlap = 1 - abs(rival.offset - lane) / width
                    cost += (.5 + .5 * overlap) * (cfg.pass_bonus + max(closing, 0) * cfg.horizon)
            elif -cfg.follow_gap < gap < 0 and abs(rival.offset - lane) < cfg.width < abs(
                    rival.offset - offset) + .02:
                cost += .5         # Do not cut in right in front of someone.
        return cost

    def act(self, pose, speed, rivals=(), dt=.02):
        """``pose`` is x, y and yaw; ``speed`` counts along the middle line. Returns push and turn."""
        cfg, track = self.cfg, self.track
        s, offset = track.locate(pose[:2])
        self.wait -= dt
        if self.wait <= 0:
            self.wait = cfg.decide_every
            # How much of the stretch that comes next is a turn.
            stretch = max(max(speed, .15) * cfg.horizon, 1.)
            turning = sum(track.curve(s + stretch * i / 5) for i in range(6)) / 6
            self.goal = min(self.lanes(), key=lambda lane: self._cost(
                lane, s, offset, speed, rivals, turning))
        step = cfg.lane_change * dt
        self.line += min(max(self.goal - self.line, -step), step)

        target = track.point(s + cfg.lookahead + cfg.lookahead_time * max(speed, 0.), self.line)
        bearing = math.atan2(target[1] - pose[1], target[0] - pose[0]) - pose[2]
        bearing = math.remainder(bearing, 2 * math.pi)
        turn = cfg.turn_gain * bearing / cfg.full_turn

        push, self.mode = cfg.effort, "race"
        reach = cfg.brake_time * max(speed, 0.)
        if any(track.curve(s + reach * i / 3) for i in range(4)):
            safe = cfg.corner_rate * track.radius  # The inside line covers more track per metre.
            push = min(push, max(cfg.corner_push, 5. * (safe - speed) + 1.))
        if cfg.aware:
            for rival in rivals:
                # On the inside of a turn, ducks are closer than the middle line says.
                gap = track.gap(s, rival.s) * (1 - track.curve(s) * offset / track.radius)
                if (0 < gap < cfg.follow_gap + cfg.glide_time * max(speed - rival.speed, 0.)
                        and abs(rival.offset - offset) < cfg.width * .8):
                    # Settle at the other's speed, a little closer than this gap.
                    wanted = rival.speed + 1. * (gap - cfg.length) - .05
                    least = cfg.wait_push * track.curve(s + reach / 2)
                    push = min(push, max(least, min(1., 5. * (wanted - speed) + .5)))
                    self.mode = "wait"
                elif abs(gap) < 2 * cfg.follow_gap and abs(self.goal - rival.offset) >= cfg.width * .8:
                    self.mode = "pass" if self.mode == "race" and gap > 0 else self.mode
        return push, float(np.clip(turn, -1., 1.))
