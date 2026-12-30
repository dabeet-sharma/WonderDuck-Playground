// Pedals with the legs and balances by steering with the head.
// Follows src/mjlab_microduck/wonderduck/bicycle/rider.py and simulate.py.

import { CONTROL_DT, SkillWorld } from './world.js';

const WHEEL = .05, WHEELBASE = .142, HEAD_ANGLE = 70 * Math.PI / 180, CRANK = .015, REAR_HUB = [-.03, -.1];
const HIP = [.00016, -.0123], THIGH = [-.035783, -.022004], SHIN = [0, -.042], PEDAL = [.005, -.031];
const MAX_SPEED = .6, MAX_TURN = .8, TURN_LIMIT = 1, LEARNING = .25, STOPPED = .35, SETTLING = .08;
const LEFT = [2, 3, 4], RIGHT = [11, 12, 13], YAW = 7;      // hip pitch, knee, ankle; head yaw
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const wrap = (angle) => Math.atan2(Math.sin(angle), Math.cos(angle));
const add = (...points) => points.reduce(([x, z], [u, v]) => [x + u, z + v]);
const turn = (angle, [x, z]) =>
  [x * Math.cos(angle) + z * Math.sin(angle), -x * Math.sin(angle) + z * Math.cos(angle)];

const pedalPosition = ([hip, knee, ankle]) =>
  add(HIP, turn(hip, THIGH), turn(hip - knee, SHIN), turn(hip - knee + ankle, PEDAL));

// Left-leg angles that put the pedal's axle at a point, with the foot level.
function legAngles([x, z]) {
  const rx = x - HIP[0] - PEDAL[0], rz = z - HIP[1] - PEDAL[1], a = Math.hypot(...THIGH), b = Math.hypot(...SHIN);
  const bend = Math.acos(clamp((rx * rx + rz * rz - a * a - b * b) / (2 * a * b), -1, 1));
  const thigh = Math.atan2(rz, rx) - Math.atan2(b * Math.sin(bend), a + b * Math.cos(bend));
  const hip = wrap(Math.atan2(THIGH[1], THIGH[0]) - thigh), knee = wrap(hip - wrap(-Math.PI / 2 - thigh - bend));
  return [hip, knee, knee - hip];
}

// Joint angles of both legs, aiming the feet `effort` crank lengths beyond the pedals.
function crankTargets(phase, effort) {
  const x = CRANK * (Math.sin(phase) + effort * Math.cos(phase)), z = CRANK * (Math.cos(phase) - effort * Math.sin(phase));
  return [...legAngles([REAR_HUB[0] + x, REAR_HUB[1] + z]), ...legAngles([REAR_HUB[0] - x, REAR_HUB[1] - z])];
}

function crankPhase(joints) {
  const left = pedalPosition(LEFT.map((i) => joints[i])), right = pedalPosition(RIGHT.map((i) => -joints[i]));
  return Math.atan2(left[0] - right[0], left[1] - right[1]);
}

function pose(phase, steer, effort) {
  const target = Array(14).fill(0);
  crankTargets(phase, effort).forEach((value, i) => { target[i < 3 ? LEFT[i] : RIGHT[i - 3]] = i < 3 ? value : -value; });
  target[YAW] = steer;
  return target;
}

export class Bicycle extends SkillWorld {
  constructor(...args) {
    super(...args);
    [this.duck] = this.riders;
    this.reset();
  }

  reset() {
    this.start();
    this.oldSpeeds = this.duck.speeds;
    this.turned = this.trim = 0;       // beyond what was asked, and how crooked its load is
  }

  // Leaning to the right is positive.
  get lean() { const g = this.duck.gravity; return Math.atan2(-g[1], -g[2]); }
  get fallen() { return Math.abs(this.lean) > 35 * Math.PI / 180; }
  get pace() {
    const { data, duck } = this, m = data.xmat, t = 9 * duck.trunk, v = duck.rootSpeed;
    return m[t] * data.qvel[v] + m[t + 3] * data.qvel[v + 1] + m[t + 6] * data.qvel[v + 2];
  }

  // Requested speed, up to 0.6 m/s, and turn, up to 0.8 rad/s. Zero speed stops it and holds the pedals level.
  // The feet are always on the pedals here, so the Python version's care for loose feet is left out.
  ride(speed, turning) {
    const g = this.settings.gains, { duck, lean } = this, gyro = duck.gyro, joints = duck.joints, speeds = this.oldSpeeds;
    this.oldSpeeds = duck.speeds;
    speed = clamp(speed, 0, MAX_SPEED);
    let goal = clamp(turning, -MAX_TURN, MAX_TURN);
    this.turned = speed ? clamp(this.turned + (gyro[2] - goal) * CONTROL_DT, -g.max_heading, g.max_heading) : 0;
    if (speed) goal = clamp(goal - g.heading * this.turned, -TURN_LIMIT, TURN_LIMIT);

    const phase = crankPhase(joints), shifted = (sign) => crankPhase(joints.map((q, i) => q + sign * .005 * speeds[i]));
    const cadence = wrap(shifted(1) - shifted(-1)) / .01, rolling = cadence * WHEEL;
    if (!speed && Math.abs(rolling) < STOPPED) {
      const last = duck.targets, level = Math.sin(crankPhase(last)) < 0 ? -Math.PI / 2 : Math.PI / 2;
      const effort = clamp(g.hold * wrap(level - phase) - g.settle * cadence, -g.max_hold, g.max_hold);
      return pose(phase, 0, effort).map((q, i) => last[i] + clamp(q - last[i], -SETTLING, SETTLING));
    }
    const wanted = Math.min(Math.max(speed, rolling - g.slow_down), Math.max(rolling, 0) + g.pull_away) / WHEEL;
    const effort = clamp(g.effort * wanted + g.pace * (wanted - cadence), -g.max_effort, g.max_effort);

    const pace = Math.max(Math.abs(rolling), .25);
    if (rolling > LEARNING) {
      const crooked = clamp(lean + rolling * gyro[2] / 9.81, -g.max_trim, g.max_trim);
      this.trim += g.trim * CONTROL_DT * (crooked - this.trim);
    }
    // A steady turn needs a lean toward the inside and a matching steering angle.
    const leanGoal = this.trim - pace * (goal + g.turn * clamp(goal - gyro[2], -1.5, 1.5)) / 9.81;
    const ahead = goal * WHEELBASE / (pace * Math.sin(HEAD_ANGLE)), scale = (.5 / pace) ** 2;
    let steer = clamp(ahead - scale * (g.lean * (lean - leanGoal) + g.lean_rate * gyro[0]), -g.max_steer, g.max_steer);
    if (!speed) steer *= clamp((Math.abs(rolling) - STOPPED) / .15, 0, 1);
    steer += g.lead * (steer - joints[YAW]);
    return pose(phase + g.delay * cadence, steer, effort);
  }

  step(speed, turning) {
    this.duck.targets = this.ride(speed, turning);
    super.step();
  }

  // Shoves the duck and its bicycle sideways.
  push(speed) {
    const { data, duck } = this, m = data.xmat, t = 9 * duck.trunk;
    data.qvel[duck.rootSpeed] += speed * m[t + 1];
    data.qvel[duck.rootSpeed + 1] += speed * m[t + 4];
  }
}
