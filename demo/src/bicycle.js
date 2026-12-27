// Pedals with the legs and balances by steering with the head.
// Follows src/mjlab_microduck/wonderduck/bicycle/rider.py and simulate.py.

import { SkillWorld } from './world.js';

const WHEEL = .05, WHEELBASE = .142, HEAD_ANGLE = 70 * Math.PI / 180, CRANK = .015, REAR_HUB = [-.03, -.1];
const HIP = [.00016, -.0123], THIGH = [-.035783, -.022004], SHIN = [0, -.042], PEDAL = [.005, -.031];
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

function crankTargets(phase) {
  const x = CRANK * Math.sin(phase), z = CRANK * Math.cos(phase);
  return [...legAngles([REAR_HUB[0] + x, REAR_HUB[1] + z]), ...legAngles([REAR_HUB[0] - x, REAR_HUB[1] - z])];
}

function crankPhase(joints) {
  const left = pedalPosition(LEFT.map((i) => joints[i])), right = pedalPosition(RIGHT.map((i) => -joints[i]));
  return Math.atan2(left[0] - right[0], left[1] - right[1]);
}

function pose(phase, steer, effort) {
  const now = crankTargets(phase), ahead = crankTargets(phase + .05), behind = crankTargets(phase - .05);
  const target = Array(14).fill(0);
  now.forEach((value, i) => {
    value += effort * (ahead[i] - behind[i]) / .1;
    target[i < 3 ? LEFT[i] : RIGHT[i - 3]] = i < 3 ? value : -value;
  });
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
  }

  // Leaning to the right is positive.
  get lean() { const g = this.duck.gravity; return Math.atan2(-g[1], -g[2]); }
  get fallen() { return Math.abs(this.lean) > 35 * Math.PI / 180; }
  get pace() {
    const { data, duck } = this, m = data.xmat, t = 9 * duck.trunk, v = duck.rootSpeed;
    return m[t] * data.qvel[v] + m[t + 3] * data.qvel[v + 1] + m[t + 6] * data.qvel[v + 2];
  }

  // Requested speed, up to 0.6 m/s, and turn, up to 0.5 rad/s.
  ride(speed, turning) {
    const g = this.settings.gains, { duck, lean } = this, gyro = duck.gyro, joints = duck.joints, speeds = this.oldSpeeds;
    this.oldSpeeds = duck.speeds;
    const phase = crankPhase(joints), shifted = (sign) => crankPhase(joints.map((q, i) => q + sign * .005 * speeds[i]));
    const cadence = wrap(shifted(1) - shifted(-1)) / .01, wanted = clamp(speed, 0, .6) / WHEEL;
    const effort = clamp(g.effort * wanted + g.pace * (wanted - cadence), -g.max_effort, g.max_effort);
    const pace = Math.max(Math.abs(cadence) * WHEEL, .25), goal = clamp(turning, -.5, .5);
    // A steady turn needs a lean toward the inside and a matching steering angle.
    const leanGoal = -pace * (goal + g.turn * clamp(goal - gyro[2], -1.5, 1.5)) / 9.81;
    const ahead = goal * WHEELBASE / (pace * Math.sin(HEAD_ANGLE)), scale = (.5 / pace) ** 2;
    const steer = clamp(ahead - scale * (g.lean * (lean - leanGoal) + g.lean_rate * gyro[0]), -g.max_steer, g.max_steer);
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
