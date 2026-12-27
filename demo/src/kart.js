// Two ducks in go-karts. Each duck moves its kart only by pushing the two pedals with its feet.
//
// This follows src/mjlab_microduck/wonderduck/kart/ (simulate.py, pose.py, track.py). demo/tests/compare-kart.mjs
// checks that both give the same motion.

import { Servos } from './servos.js';

const SUBSTEPS = 4, PHYSICS_DT = .005;
const DELAY = 4;               // physics steps between a command and the servos
const LEG_STEP = .03, FOOT_STEP = .09, HEAD_STEP = .08;  // largest change per control step
const FOOT_TRAVEL = .79;       // ankle angle from just off the pedal to fully pressed
const MOTOR = { volts: 4.6, stall: .167, free: 32.5 };   // the kart's N20 gear motors
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// A closed line on the floor, driven anticlockwise.
export class Track {
  constructor(points) {
    this.points = points;
    this.along = [0];
    points.forEach(([x, y], i) => {
      const [u, v] = points[(i + 1) % points.length];
      this.along.push(this.along[i] + Math.hypot(u - x, v - y));
    });
    this.length = this.along.at(-1);
  }

  // The line that runs this far to the right.
  beside(distance) {
    const { points } = this, count = points.length;
    return new Track(points.map(([x, y], i) => {
      const a = points[(i + count - 1) % count], b = points[(i + 1) % count];
      const step = [b[0] - a[0], b[1] - a[1]], size = Math.hypot(...step);
      return [x + distance * step[1] / size, y - distance * step[0] / size];
    }));
  }

  // [distance along the line, distance to its left] of a position.
  locate([x, y]) {
    let best = Infinity, found;
    this.points.forEach((a, i) => {
      const b = this.points[(i + 1) % this.points.length], dx = b[0] - a[0], dy = b[1] - a[1];
      const size = this.along[i + 1] - this.along[i];
      const t = clamp(((x - a[0]) * dx + (y - a[1]) * dy) / size ** 2, 0, 1);
      const ox = x - a[0] - t * dx, oy = y - a[1] - t * dy, away = ox * ox + oy * oy;
      if (away < best) { best = away; found = [this.along[i] + t * size, (dx * oy - dy * ox) / size]; }
    });
    return found;
  }

  // [x, y, heading] on the line.
  at(along) {
    along = ((along % this.length) + this.length) % this.length;
    let i = this.along.findIndex((value) => value > along) - 1;
    if (i < 0) i = this.points.length - 1;
    const a = this.points[i], b = this.points[(i + 1) % this.points.length];
    const t = (along - this.along[i]) / (this.along[i + 1] - this.along[i]);
    return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), Math.atan2(b[1] - a[1], b[0] - a[0])];
  }
}

// The same curve as in the kart's firmware.
const pedalToDuty = (pressed) => clamp((pressed - .12) / .83, 0, 1);

class Kart {
  constructor(world, prefix, full) {
    const { model, data, race } = world, name = (text) => prefix + text;
    this.world = world;
    this.prefix = prefix;
    this.full = full;
    this.body = world.body(name('kart'));
    this.trunk = world.body(name('trunk_base'));
    const joint = (text) => world.id('mjOBJ_JOINT', name(text));
    this.root = model.jnt_qposadr[joint('kart')];
    this.rootSpeed = model.jnt_dofadr[joint('kart')];
    this.duckRoot = model.jnt_qposadr[joint('root_freejoint')];
    this.duckSpeed = model.jnt_dofadr[joint('root_freejoint')];
    this.pedals = ['left', 'right'].map((side) => model.jnt_qposadr[joint(`pedal_${side}`)]);
    this.wheels = ['left', 'right'].map((side) =>
      ({ ctrl: world.id('mjOBJ_ACTUATOR', name(`motor_${side}`)), dof: model.jnt_dofadr[joint(`wheel_${side}`)] }));
    this.servos = new Servos(model, data, world.motor, race.joints.map((text) => ({
      q: model.jnt_qposadr[joint(text)], dof: model.jnt_dofadr[joint(text)],
      ctrl: world.id('mjOBJ_ACTUATOR', name(text)) })));
    this.steps = race.joints.map((text) => /head|neck/.test(text) ? HEAD_STEP : /ankle/.test(text) ? FOOT_STEP : LEG_STEP);
    this.neck = race.joints.indexOf('neck_pitch');
    this.feet = [race.joints.indexOf('left_ankle'), race.joints.indexOf('right_ankle')];
    this.mouth = 0;
    this.rest();
  }

  rest() {
    this.wanted = [0, 0];      // pedals, 0 to 1
    this.head = [0, 0, 0, 0];  // neck pitch, head pitch, yaw, roll
    this.duty = [0, 0];
    this.target = [...this.world.race.seated];
    this.waiting = Array(DELAY).fill(this.target);
    this.servos.reset();
  }

  // On its wheels at (x, y), with the duck strapped in.
  place(x, y, yaw) {
    const { data, race } = this.world, turn = [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
    data.qpos.set([x, y, .0005, ...turn], this.root);
    data.qpos.set([x, y, race.seatHeight + .0005, ...turn], this.duckRoot);
    this.servos.places.forEach(({ q, dof }, i) => { data.qpos[q] = race.seated[i]; data.qvel[dof] = 0; });
    data.qvel.fill(0, this.rootSpeed, this.rootSpeed + 6);
    data.qvel.fill(0, this.duckSpeed, this.duckSpeed + 6);
    this.wheels.forEach(({ dof }) => { data.qvel[dof] = 0; });
    this.rest();
  }

  // Every 20 ms: the robot's software moves the feet and the head.
  control() {
    const wanted = [...this.world.race.seated];
    this.head.forEach((value, i) => { wanted[this.neck + i] += value; });
    this.feet.forEach((foot, side) => { wanted[foot] += (side ? -1 : 1) * FOOT_TRAVEL * clamp(this.wanted[side], 0, 1); });
    this.target = this.target.map((value, i) => value + clamp(wanted[i] - value, -this.steps[i], this.steps[i]));
  }

  // Every 5 ms: servos, pedal sensors and the kart's own controller.
  physics() {
    const { data } = this.world;
    this.waiting.push(this.target);
    this.servos.drive(this.waiting.shift());
    this.wheels.forEach(({ ctrl, dof }, side) => {
      const goal = pedalToDuty(this.pressed(side));
      this.duty[side] += clamp(goal - this.duty[side], -PHYSICS_DT / .1, PHYSICS_DT / .3);
      data.ctrl[ctrl] = MOTOR.stall * (this.duty[side] * MOTOR.volts / 6 - data.qvel[dof] / MOTOR.free);
    });
  }

  // How far a pedal is down, 0 to 1.
  pressed(side) { return this.world.data.qpos[this.pedals[side]] / this.full[side]; }

  get pose() {
    const { xpos, xmat } = this.world.data, b = this.body;
    return [xpos[3 * b], xpos[3 * b + 1], Math.atan2(xmat[9 * b + 3], xmat[9 * b])];
  }

  get speed() {
    const { qvel } = this.world.data, yaw = this.pose[2];
    return qvel[this.rootSpeed] * Math.cos(yaw) + qvel[this.rootSpeed + 1] * Math.sin(yaw);
  }

  // The gyro's turn about the vertical.
  get yawRate() {
    const { qvel, xmat } = this.world.data, d = this.duckSpeed + 3, m = 9 * this.trunk + 6;
    return xmat[m] * qvel[d] + xmat[m + 1] * qvel[d + 1] + xmat[m + 2] * qvel[d + 2];
  }

  get upright() {
    const { xmat } = this.world.data;
    return xmat[9 * this.trunk + 8] > .8 && xmat[9 * this.body + 8] > .8;
  }
}

export class KartWorld {
  // `scene` and `race` are demo/assets/race.xml and race.json; `robot` is robot.json.
  constructor(mujoco, scene, race, robot) {
    this.mujoco = mujoco;
    this.model = mujoco.MjModel.from_xml_string(scene);
    this.data = new mujoco.MjData(this.model);
    this.race = race;
    this.motor = robot.motor;
    this.id = (kind, name) => mujoco.mj_name2id(this.model, mujoco.mjtObj[kind].value ?? mujoco.mjtObj[kind], name);
    this.body = (name) => this.id('mjOBJ_BODY', name);
    this.karts = race.full.map((full, i) => new Kart(this, `${i}/`, full));
  }

  start(poses) {
    this.mujoco.mj_resetData(this.model, this.data);
    this.karts.forEach((kart, i) => kart.place(...poses[i]));
    this.mujoco.mj_forward(this.model, this.data);
  }

  // One 20 ms control period.
  step() {
    for (const kart of this.karts) kart.control();
    for (let i = 0; i < SUBSTEPS; i++) {
      for (const kart of this.karts) kart.physics();
      this.mujoco.mj_step(this.model, this.data);
    }
  }
}
