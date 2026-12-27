// Balances on the board and steers by leaning. Follows src/mjlab_microduck/wonderduck/skateboard/.

import { CONTROL_DT as DT, SkillWorld } from './world.js';

const HIP = 2, KNEE = 3, ANKLE = 4, YAW = 7, MIRROR = 9;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export class Skateboard extends SkillWorld {
  constructor(...args) {
    super(...args);
    [this.duck] = this.riders;
    this.board = this.body('skateboard');
    this.boardSpeed = this.model.jnt_dofadr[this.id('mjOBJ_JOINT', 'skateboard')];
    this.reset();
  }

  // `slope` is how much the floor falls along x, in radians.
  reset(slope = 0) {
    this.model.opt.gravity.set([9.81 * Math.sin(slope), 0, -9.81 * Math.cos(slope)]);
    this.down = [Math.sin(slope), 0, -Math.cos(slope)];
    this.start();
    this.turned = this.time = 0;
  }

  // Where the board is and which way it points.
  get pose() {
    const { xpos, xmat } = this.data, b = this.board;
    return [xpos[3 * b], xpos[3 * b + 1], Math.atan2(xmat[9 * b + 3], xmat[9 * b])];
  }

  get speed() {
    const { qvel, xmat } = this.data, v = this.boardSpeed, m = 9 * this.board;
    return xmat[m] * qvel[v] + xmat[m + 3] * qvel[v + 1] + xmat[m + 6] * qvel[v + 2];
  }

  get riding() {
    const [x, y, z] = this.duck.position, [u, v] = this.pose;
    return this.duck.gravity[2] < -.6 && Math.hypot(x - u, y - v) < .11 && z > .11;
  }

  // `heading` is where to ride, in radians to the left of the direction at the start.
  balance(heading) {
    const c = this.settings.rider, gyro = this.duck.gyro, gravity = this.duck.gravity;
    this.turned += gyro[2] * DT;
    this.time += DT;
    const share = Math.min(1, this.time / c.ease_in);
    // Facing sideways, leaning forward turns right and leaning back turns left.
    const lean = -c.lean_per_heading * (heading - this.turned) + c.lean_damping * gyro[2];
    const error = gravity[0] - share * clamp(lean, -c.max_lean, c.max_lean), targets = [...this.settings.home];
    const corrections = [c.ankle_gains[0] * error + c.ankle_gains[1] * gyro[1],
      c.hip_gains[0] * error + c.hip_gains[1] * gyro[1], 0];
    [ANKLE, HIP, KNEE].forEach((joint, i) => {
      const change = clamp(c.stance[i] + corrections[i], -c.limit, c.limit);
      targets[joint] += change;
      targets[joint + MIRROR] -= change;
    });
    targets[YAW] = share * c.look;
    return targets;
  }

  step(heading) {
    this.duck.targets = this.balance(heading).map((value, i) => clamp(value, ...this.duck.limits[i]));
    super.step();
  }
}
