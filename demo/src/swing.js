// Pumps the swing from the gyroscope alone. Follows src/mjlab_microduck/wonderduck/swing/pump.py and simulate.py.

import { CONTROL_DT as DT, SkillWorld } from './world.js';

const SWING_RATE = 4.6, LEAK = 1, BRAKE_SIZE = .2, KICK = .69;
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
    this.smooth = this.duck.joints;
  }

  // How far the seat is from hanging straight down, forward positive, in radians.
  get angle() {
    const [x, , z] = this.duck.position;
    return Math.atan2(x - this.settings.qpos[0], this.settings.anchorHeight - z);
  }

  pump(brake) {
    const { movement, steady, poseLimits, steadyLimits, rest, pumpMap, steadyMap, brakeShare } = this.settings;
    const [roll, pitch, yaw] = this.gyro;
    this.lean += DT * (pitch - this.lean / LEAK);
    this.turned += DT * (yaw - this.turned / LEAK);
    const size = Math.hypot(this.lean, pitch / SWING_RATE);
    let phase = Math.atan2(-pitch / SWING_RATE, this.lean);
    if (this.time < KICK && !brake) phase = SWING_RATE * this.time;
    this.time += DT;
    const pumping = clamp((this.amplitude - size) / (.15 * this.amplitude), 0, 1), braking = -Math.min(size / BRAKE_SIZE, 1);
    const cycle = [Math.cos(phase), Math.sin(phase), Math.cos(2 * phase), Math.sin(2 * phase)];
    const values = movement.map((row, i) =>
      clamp(row[0] + (brake ? braking * brakeShare[i] : pumping) * dot(row.slice(1), cycle), ...poseLimits[i]));
    const level = steady.map((row, i) => clamp(dot(row, [roll, yaw, this.turned]), -steadyLimits[i], steadyLimits[i]));
    return rest.map((value, i) => value + dot(pumpMap[i], values) + dot(steadyMap[i], level));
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
