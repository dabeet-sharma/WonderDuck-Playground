"""The rig's flight computer and its three fans.

Two fans in the wings turn opposite ways and carry most of the weight. The tail fan carries the rest and leans
sideways on a servo to turn the rig, so no fan has to speed up or slow down to steer.

Assumed, not measured: the 7-inch wing fans. No thrust table was found for them on a 4-cell battery, so they are
given 1.7 kg of thrust at full throttle and the efficiency of the measured 5-inch set at the same load per disc
area. The guards are taken to cost a tenth of the thrust. Measure one motor before buying the rest.
"""

import math

import numpy as np

G = 9.81
# Thrust in grams and electrical power in watts of a T-Motor P2306 KV2550 with a 5.1-inch three-blade propeller at
# 16.8 V, from the maker's table.
MEASURED_5_INCH = np.array([[0, 0], [154, 38.4], [405, 121.7], [640, 229], [944, 387], [1340, 627]])
GUARD_LOSS = .1
MAX_THRUST = np.array([1.700, 1.700, 1.340]) * G * (1 - GUARD_LOSS)      # N: left wing, right wing, tail
DIAMETER = np.array([7., 7., 5.])                                          # inches
SPIN = np.array([1., -1., 1.])
TORQUE_PER_THRUST = np.array([.0224, .0224, .016])                         # m, reaction torque of each propeller
LAG = np.array([1.35, 1.35, 1.])                                           # the big fans answer more slowly
TAIL_LEAN_LIMIT, TAIL_LEAN_RATE = .6, 7.                                   # rad, rad/s
CUT_TILT = math.radians(40.)          # the computer stops the fans when the rig tips this far
BATTERY_WH, USABLE = 22.2, .8


def watts(thrust, diameter):
    """Electrical power for a thrust in N, scaled from the measured 5-inch set by disc area."""
    area = (diameter / 5.) ** 2
    return float(np.interp(thrust / G * 1000 / area, MEASURED_5_INCH[:, 0], MEASURED_5_INCH[:, 1]) * area)


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Flight:
    """One flight: up to `height`, `forward` metres ahead, a side gust, then down. step() returns the force and
    torque on the rig for the next physics step.

    Where the rig is comes from a height and position sensor under it (a range finder with optical flow), modelled
    as noise and a delay of 60 ms. Each flight draws its own fan strengths, lags, sensor errors and weight error.
    """

    ATTITUDE, RATE, VELOCITY, LEAD = 7., 18., 2., .04          # gains
    INERTIA = np.array([.018, .012, .026])                      # what the computer believes, kg m2

    def __init__(self, model, data, body, mass, balance_x, fans, seed, *, height=.8, forward=1.5, gust=3.,
                 seconds=25., failed_fan=None, failure_time=8., tether=None):
        self.model, self.data, self.body, self.mass, self.fans = model, data, body, mass, np.asarray(fans, float)
        self.balance_x, self.height, self.forward, self.gust, self.seconds = balance_x, height, forward, gust, seconds
        self.failed_fan, self.failure_time, self.tether = failed_fan, failure_time, tether
        rng = self.rng = np.random.default_rng(seed)
        self.gain = rng.uniform(.95, 1.05, 3)                   # each fan a little stronger or weaker than told
        self.lag = LAG * rng.uniform(.03, .06)                  # s
        self.level_error = np.radians(rng.normal(0, 1, 2))      # what the computer takes for level
        self.weight_error = rng.uniform(.95, 1.05)
        self.gust_side = rng.choice([-1, 1])
        self.dof = int(model.jnt_dofadr[model.body_jntadr[body]])
        self.start, self.home = data.time, data.xpos[body].copy()
        rotation = data.xmat[body].reshape(3, 3)
        self.heading = math.atan2(rotation[1, 0], rotation[0, 0])
        self.thrust, self.smoothed, self.tail_lean = np.zeros(3), np.zeros(3), 0.
        self.tilt_sum, self.speed_sum = np.zeros(3), np.zeros(3)
        self.lean_wanted, self.thrust_wanted = np.zeros(2), 0.
        self.readings, self.steps, self.cut, self.cut_time, self.done = [], 0, False, None, False
        self.power = []
        self.log = dict(tilt_deg=0., throttle=0., height=0., travelled=0., tail_lean_deg=0., touchdown_speed=None,
                        lowest_after_failure=None)

    def time(self):
        return self.data.time - self.start

    def target(self, t):
        T = self.seconds
        target = self.home.copy()
        target[2] += np.interp(t, [1, 3.5, T - 6, T - 1.5], [0, self.height, self.height, -.2])
        ahead = np.interp(t, [T - 15, T - 11], [0, self.forward])
        target[:2] += ahead * math.cos(self.heading), ahead * math.sin(self.heading)
        return target

    def step(self):
        model, data, rng, t = self.model, self.data, self.rng, self.time()
        dt = model.opt.timestep
        rotation = data.xmat[self.body].reshape(3, 3)
        position = data.xpos[self.body].copy()
        velocity, spin = data.qvel[self.dof:self.dof + 3].copy(), data.qvel[self.dof + 3:self.dof + 6].copy()
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        tilt = math.acos(min(1., rotation[2, 2]))
        height = position[2] - self.home[2]

        # Outer loop at 50 Hz: where to lean and how hard to push, from a position that is 60 ms old.
        if self.steps % max(1, round(.02 / dt)) == 0:
            self.readings.append(np.r_[position + rng.normal(0, .012, 3), velocity + rng.normal(0, .04, 3)])
            seen = self.readings[max(0, len(self.readings) - 4)]
            wanted_speed = np.clip(1.1 * (self.target(t) - seen[:3]), [-.6, -.6, -.45], [.6, .6, .5])
            error = wanted_speed - seen[3:]
            if t > 1.2 and not self.cut:
                self.speed_sum = np.clip(self.speed_sum + error * .02 * np.array([.6, .6, 1.5]), -2., 2.)
            push = self.VELOCITY * error + self.speed_sum
            push[2] = 3.5 * error[2] + self.speed_sum[2]
            c, s = math.cos(yaw), math.sin(yaw)
            self.lean_wanted = np.clip([(c * push[0] + s * push[1]) / G, -(-s * push[0] + c * push[1]) / G], -.3, .3)
            believed_mass = self.mass / self.weight_error
            self.thrust_wanted = float(np.clip(believed_mass * (G + push[2]), 0, 1.8 * self.mass * G)) if t > 1 else 0.
            self.thrust_wanted *= min(1., max(0., (t - 1) / .6))          # spool up over 0.6 s
        self.steps += 1

        # Inner loop: hold the lean.
        pitch = math.atan2(-rotation[2, 0], rotation[2, 2]) + self.level_error[0]
        roll = math.atan2(rotation[2, 1], rotation[2, 2]) + self.level_error[1]
        error = np.array([self.lean_wanted[1] - roll, self.lean_wanted[0] - pitch, wrap(self.heading - yaw)])
        if t > 1.3 and not self.cut:
            self.tilt_sum = np.clip(self.tilt_sum + error * dt * np.array([4, 4, 1.]), -1.2, 1.2)
        rate_error = np.array([self.ATTITUDE, self.ATTITUDE, 2.5]) * error - (spin + rng.normal(0, .03, 3))
        torque = self.INERTIA * (np.array([self.RATE, self.RATE, 6.]) * rate_error
                                 + 3 * self.tilt_sum * np.array([1, 1, .5]))
        # Three fans give lift, roll and pitch. Turning comes from leaning the tail fan.
        arms = np.vstack([np.ones(3), self.fans[:, 1], -(self.fans[:, 0] - self.balance_x)])
        command = np.linalg.solve(arms, np.r_[self.thrust_wanted, torque[:2]])
        lean = 0.
        if self.thrust_wanted > 3:
            own_twist = (SPIN * TORQUE_PER_THRUST * np.clip(command, 0, None)).sum()
            lean = (torque[2] - own_twist) / (-(self.fans[2, 0] - self.balance_x) * max(command[2], 1.))
        lean = float(np.clip(lean, -TAIL_LEAN_LIMIT, TAIL_LEAN_LIMIT))
        self.tail_lean += float(np.clip((lean - self.tail_lean) / .04, -TAIL_LEAN_RATE, TAIL_LEAN_RATE)) * dt
        # The fans answer late, so the command leads a little.
        self.smoothed += (command - self.smoothed) * dt / .015
        command = np.clip(command + self.LEAD * (command - self.smoothed) / .015, 0, MAX_THRUST)
        if tilt > CUT_TILT and not self.cut:
            self.cut, self.cut_time, self.log["tipped_at"] = True, t, round(t, 2)
        if self.cut or t < 1.:
            command = np.zeros(3)
        if self.failed_fan is not None and t > self.failure_time:
            command[self.failed_fan] = 0.
        self.thrust += (command - self.thrust) * dt / self.lag

        # What the air does to the rig.
        near_ground = 1 + .12 * math.exp(-max(height, 0.) / .12)
        wrench, centre = np.zeros(6), data.xipos[self.body]
        for i in range(3):
            axis = np.array([0., -math.sin(self.tail_lean), math.cos(self.tail_lean)]) if i == 2 else np.array([0, 0, 1.])
            force = rotation @ axis * self.thrust[i] * self.gain[i] * near_ground
            wrench[:3] += force
            wrench[3:] += np.cross(position + rotation @ self.fans[i] - centre, force)
            wrench[3:] += rotation @ (axis * SPIN[i] * TORQUE_PER_THRUST[i] * self.thrust[i])
        T = self.seconds
        wind = np.array([0, self.gust_side * self.gust, 0]) if T - 10 < t < T - 8.8 else np.zeros(3)
        air = wind - velocity
        wrench[:3] += .5 * 1.225 * 1.1 * .05 * np.linalg.norm(air) * air + .10 * air
        if self.tether is not None:
            wrench[:3] += self.tether(t, position, velocity, self.home)

        log = self.log
        if t > 1.5 and not self.cut:
            log["tilt_deg"] = max(log["tilt_deg"], math.degrees(tilt))
            log["throttle"] = max(log["throttle"], float((self.thrust / MAX_THRUST).max()))
            log["height"] = max(log["height"], float(height))
            log["travelled"] = max(log["travelled"], float(np.linalg.norm((position - self.home)[:2])))
            log["tail_lean_deg"] = max(log["tail_lean_deg"], abs(math.degrees(self.tail_lean)))
            if 4 < t < 8:
                self.power.append(sum(watts(self.thrust[i], DIAMETER[i]) for i in range(3)))
            if t > T - 5 and height < .025 and abs(velocity[2]) < .12:       # it is down: stop the fans
                self.cut, self.cut_time, log["landed_at"] = True, t, round(t, 2)
        if t > T - 6 and log["touchdown_speed"] is None and height < .006:
            log["touchdown_speed"] = round(float(-velocity[2]), 2)
        if self.failed_fan is not None and t > self.failure_time:
            low = log["lowest_after_failure"]
            log["lowest_after_failure"] = float(height) if low is None else min(low, float(height))
        # After a fan failure the flight is followed for three more seconds, to see where the rig ends up.
        if self.cut and self.thrust.max() < .05 and (self.failed_fan is None or t > self.cut_time + 3.):
            self.done = True
            return np.zeros(6)
        return wrench

    def hover_watts(self):
        return float(np.mean(self.power)) if self.power else None

    def summary(self):
        power = self.hover_watts()
        result = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.log.items()}
        result["hover_watts"] = round(power) if power else None
        result["minutes_per_battery"] = round(BATTERY_WH * USABLE / power * 60, 1) if power else None
        return result


def safety_line(anchor_height=2.2, slack=1.95, held=1.25):
    """A line from a point above the start to the top of the rig. A helper takes up its slack once the rig is up."""
    def pull(t, position, velocity, home):
        line = position + (-.04, 0, .3) - (home + (0, 0, anchor_height))
        length = np.linalg.norm(line)
        limit = np.interp(t, [0, 3.5, 5], [slack, slack, held])
        if length <= limit:
            return np.zeros(3)
        return -line / length * max(0., (length - limit) * 400 + 25 * (velocity @ line) / length)
    return pull
