// The trained moves that the duck does on the spot, and what each network is told while it runs.
// A move is in charge of the joints for `steps` control steps of 20 ms; then the next move in
// `then` takes over, or Hiwonder's standing network, which also gets the duck back on its feet.
// Each follows the test of its skill in src/mjlab_microduck/wonderduck/.

const TAU = 2 * Math.PI, STEP = .02;
const wrap = (angle) => angle - TAU * Math.round(angle / TAU);

// Counts how far the duck has turned, from its gyro and the direction of gravity at the start.
export class Compass {
  constructor(down, gyro = null) {
    const size = Math.hypot(...down), [x, y, z] = [...down].map((value) => -value / size);
    const roll = Math.atan2(y, z), pitch = Math.atan2(-x, Math.hypot(y, z));
    const cr = Math.cos(roll / 2), sr = Math.sin(roll / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    this.quaternion = [cr * cp, sr * cp, cr * sp, -sr * sp];
    this.turned = 0;
    this.heading = this.yaw();
    this.gyro = gyro && [...gyro];
  }

  yaw() {
    const [w, x, y, z] = this.quaternion;
    return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
  }

  // Takes the next gyro reading, one control step after the last. Returns the turn so far.
  update(gyro) {
    const rate = this.gyro ? this.gyro.map((value, i) => (value + gyro[i]) / 2) : [...gyro];
    this.gyro = [...gyro];
    const speed = Math.hypot(...rate) + 1e-12, half = speed * STEP / 2;
    const [w, x, y, z] = this.quaternion, a = Math.cos(half), [b, c, d] = rate.map((value) => Math.sin(half) * value / speed);
    this.quaternion = [w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c,
      w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a];
    const heading = this.yaw();
    this.turned += wrap(heading - this.heading);
    this.heading = heading;
    return this.turned;
  }
}

const gyro = (obs) => obs.subarray(0, 3), down = (obs) => obs.subarray(3, 6);

// One full turn on one foot. The network sees a clock and the turn that is left.
const pirouette = () => {
  let compass;
  return {
    net: 'pirouette', steps: 70,
    observe(obs, step) {
      if (compass) compass.update(gyro(obs));
      else compass = new Compass(down(obs), gyro(obs));
      obs[48] = step / 70;
      obs[50] = TAU - compass.turned;
    },
  };
};

// The pose the robot's own program is in when the headstand starts, as the network's last action.
const SETTLED = [-.01988, -.084759, -.389621, -.041503, .356091, .285178, .428532, -.008422, .001141,
  .031818, .087306, .39343, .010875, -.382988];

// Tips forward onto its head and stays there until `duck.finish()`. The network sees how far
// round it has tipped and whether it is up, which the robot's own program counts the same way.
const headstand = () => {
  let angle = 0, before = null, inverted = false, up = false;
  return {
    net: 'headstand', steps: Infinity, then: () => ({ net: 'headstand-down', steps: 75 }),
    begin(duck) { duck.lastAction.set(SETTLED.map((target, i) => target - duck.networks.headstand.reference[i])); },
    get up() { return up; },
    observe(obs) {
      const [x, y, z] = down(obs), pitch = Math.atan2(x, -z), change = before === null ? 0 : wrap(pitch - before);
      const level = Math.abs(y) <= .5;
      before = pitch;
      if (!up) {
        if (change <= 0 || level) angle += change;
        inverted ||= level && z > .5;
        up = inverted && level && angle >= 170 * Math.PI / 180 && z >= Math.cos(Math.PI / 6);
      }
      obs[48] = Math.min(1, Math.max(0, angle / TAU));
      obs[49] = up ? 1 : 0;
    },
  };
};

export const MOVES = {
  flip: () => ({ net: 'flip', steps: 50 }),
  cartwheel: () => ({ net: 'cartwheel', steps: 50 }),
  'cartwheel-left': () => ({ net: 'cartwheel-left', steps: 50 }),
  breakdance: () => ({ net: 'breakdance', steps: 150 }),
  pirouette,
  headstand,
};
