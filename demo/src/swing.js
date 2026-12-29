// Pumps the swing from the gyroscope alone. Follows src/mjlab_microduck/wonderduck/swing/pump.py and simulate.py.

import { CONTROL_DT as DT, SkillWorld } from './world.js';

const SWING_RATE = 4.6, LEAK = 1, BIAS = 4, BRAKE_SIZE = .1, KICK = .69,
  EASE = 1.49, CALM_SIZE = .12, CALM = 1.49, LONGEST_BRAKE = 24.99;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);

export class Swing extends SkillWorld {
  constructor(...args) {
    super(...args);
    [this.duck] = this.riders;
    this.reset();
  }

  reset() {
    this.start();
    this.time = this.lean = this.turned = 0;
    this.amplitude = .85;      // swing size, in radians, where it eases off
    this.gyro = [0, 0, 0];
    this.bias = [0, 0, 0];
    this.share = this.calm = this.braked = 0;   // share: 0 in the home pose, 1 on the swing
    this.smooth = this.duck.joints;
  }

  // How far the seat is from hanging straight down, forward positive, in radians.
  get angle() {
    const [x, , z] = this.duck.position;
    return Math.atan2(x - this.settings.qpos[0], this.settings.anchorHeight - z);
  }

  pump(brake) {
    const { movement, steady, poseLimits, steadyLimits, rest, home, pumpMap, steadyMap, brakeShare } = this.settings;
    if (brake && !this.share && !this.calm) this.share = 1;
    this.bias = this.bias.map((value, i) => value + DT / BIAS * (this.gyro[i] - value));
    const [roll, pitch, yaw] = this.gyro.map((value, i) => value - this.bias[i]);
    this.lean += DT * (pitch - this.lean / LEAK);
    this.turned += DT * (yaw - this.turned / LEAK);
    const size = Math.hypot(this.lean, pitch / SWING_RATE);
    if (brake) {
      this.braked += DT;
      if (this.braked >= LONGEST_BRAKE) this.calm = CALM;
      else if (this.calm < CALM) this.calm = size < CALM_SIZE ? Math.min(this.calm + DT, CALM) : 0;
    } else {
      this.calm = this.braked = 0;
      if (!this.share) this.time = 0;
    }
    this.share = clamp(this.share + (this.calm >= CALM ? -DT : DT) / EASE, 0, 1);
    let phase = Math.atan2(-pitch / SWING_RATE, this.lean);
    if (this.time < KICK && !brake) phase = SWING_RATE * this.time;
    if (this.share >= 1) this.time += DT;
    const pumping = clamp((this.amplitude - size) / (.15 * this.amplitude), 0, 1), braking = -Math.min(size / BRAKE_SIZE, 1);
    const cycle = [Math.cos(phase), Math.sin(phase), Math.cos(2 * phase), Math.sin(2 * phase)];
    const values = movement.map((row, i) =>
      clamp(row[0] + (brake ? braking * brakeShare[i] : pumping) * dot(row.slice(1), cycle), ...poseLimits[i]));
    const level = steady.map((row, i) => clamp(dot(row, [roll, yaw, this.turned]), -steadyLimits[i], steadyLimits[i]));
    return rest.map((value, i) =>
      home[i] + this.share * (value + dot(pumpMap[i], values) + dot(steadyMap[i], level) - home[i]));
  }

  step(brake = false) {
    const { smoothing, gyroSmoothing } = this.settings, targets = this.pump(brake);
    this.smooth = targets.map((value, i) => smoothing[i] * value + (1 - smoothing[i]) * this.smooth[i]);
    this.duck.targets = this.smooth;
    super.step(() => {
      const now = this.duck.gyro;
      this.gyro = this.gyro.map((value, i) => value + gyroSmoothing * (now[i] - value));
    });
  }
}
