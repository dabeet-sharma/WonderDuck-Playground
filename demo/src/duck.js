// The simulated WonderDuck: physics, motors, networks, lift detector and temper.
//
// This follows src/mjlab_microduck/wonderduck/picked_up/ (simulate.py, reaction.py,
// tantrum.py) step for step. demo/tests/compare.mjs checks that both give the same motion.

export const CONTROL_DT = .02;
const SUBSTEPS = 4;
const JOINTS = 14;
const LAG = 4;                 // physics steps between a command and the motor
const LATENCY = 2;             // control steps between the temper and the robot
const SKILL_SECONDS = .8, CHAIN_WINDOW = .15;
const STANDING_THRESHOLD = .05;
const FRICTION_ROW = 1;        // mjCNSTR_FRICTION_DOF
const TAU = 2 * Math.PI;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

class Network {
  constructor(layers, values) {
    let at = 0;
    const take = (count) => values.subarray(at, at += count);
    this.mean = take(layers[0]);
    this.scale = take(layers[0]);
    this.layers = layers.slice(1).map((size, i) =>
      ({ weight: take(size * layers[i]), bias: take(size), out: new Float32Array(size) }));
    this.size = at;
    this.input = new Float32Array(layers[0]);
  }

  act(observation) {
    let x = this.input;
    for (let i = 0; i < x.length; i++) x[i] = (observation[i] - this.mean[i]) / this.scale[i];
    this.layers.forEach(({ weight, bias, out }, index) => {
      const width = x.length, last = index === this.layers.length - 1;
      for (let row = 0, w = 0; row < out.length; row++) {
        let sum = bias[row];
        for (let i = 0; i < width; i++) sum += weight[w++] * x[i];
        out[row] = last || sum > 0 ? sum : Math.expm1(sum);
      }
      x = out;
    });
    return x;
  }
}

// The authored kicking motion with its landing reflex; see tantrum.py for the reasons.
const L_HIP = 2, L_KNEE = 3, L_ANKLE = 4, NECK = 5, YAW = 7, ROLL = 8, R_HIP = 11, R_KNEE = 12, R_ANKLE = 13;
class Tantrum {
  constructor(standing) {
    this.standing = standing;
    this.reset();
  }

  reset() { this.timer = this.settle = 0; }

  act(obs) {
    const last = (joint) => obs[34 + joint], position = (joint) => obs[6 + joint];
    const phase = [last(L_HIP) / .42 + .02, last(L_KNEE) / .5, last(YAW) / .55 + .02, last(ROLL) / .16];
    const turned = [];
    for (const [start, hz] of [[0, 2.5], [2, 1.7]]) {
      const radius = Math.sqrt(phase[start] ** 2 + phase[start + 1] ** 2 + 1e-6);
      const gain = Math.min(radius + .14, 1) / radius;
      const x = phase[start] * gain, y = phase[start + 1] * gain, angle = TAU * hz / 50;
      turned.push(x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle));
    }
    const knees = .5 * (last(L_KNEE) - position(L_KNEE)) - .5 * (last(R_KNEE) - position(R_KNEE));
    const kicked = Math.abs(last(L_HIP) - last(R_HIP)) < 1e-4;
    const pressed = knees < (kicked ? -.02 : -.045) && !(kicked && this.settle > 0);
    const waiting = !kicked && Math.abs(last(YAW)) + Math.abs(last(ROLL)) < 1e-6;
    const loaded = pressed && (kicked || waiting);
    const less = (this.timer > .5 ? this.timer : 20) - 1;
    const kicking = !loaded && !(waiting && less > .5);
    const action = new Float32Array(JOINTS);
    if (kicking) {
      const [a, b, c, d] = turned;
      action[1] = -.15; action[10] = .15;
      action[L_HIP] = action[R_HIP] = .42 * a;
      action[L_KNEE] = action[R_KNEE] = .5 * b;
      action[L_ANKLE] = action[R_ANKLE] = .25 * b;
      action[NECK] = .12 * a; action[YAW] = .55 * c; action[ROLL] = .16 * d;
    } else {
      action.set(this.standing.act(obs));
      action[YAW] = action[ROLL] = 0;
    }
    this.timer = kicking ? 0 : waiting ? Math.max(less, loaded ? 9 : 1) : 20;
    this.settle = kicking && !kicked ? 1 : Math.max(this.settle - 1 / 18, 0);
    return action;
  }
}

class LiftDetector {
  constructor(modes) { this.modes = modes; this.reset(); }

  reset() {
    this.lifted = false;
    this.mode = null;
    this.rows = [];
    this.evidence = 0;
  }

  update(state) {
    if (state.policy !== this.mode) {
      this.mode = state.policy;
      this.rows = [];
      this.evidence = 0;
    }
    if (state.fallen) {
      this.rows = [];
      this.evidence = 0;
      return this.lifted;
    }
    const part = this.modes[this.mode];
    // Hiwonder's legs are joints 0-4 and 9-13; the right leg's axes are mirrored.
    const gap = (i) => state.targets[i] - state.joints[i], legs = [0, 1, 2, 3, 4];
    this.rows.push([
      ...legs.map((i) => (gap(i) - gap(i + 9)) / 2),
      ...legs.map((i) => Math.abs(gap(i) + gap(i + 9)) / 2),
      ...legs.map((i) => (Math.abs(state.velocities[i]) + Math.abs(state.velocities[i + 9])) / 2),
      ...state.gyro.map(Math.abs), state.gravity[2]]);
    if (this.rows.length > part.window) this.rows.shift();
    const count = this.rows.length;
    if (count < part.window) return this.lifted;
    const means = this.rows[0].map((_, i) => this.rows.reduce((sum, row) => sum + row[i], 0) / count);
    const spread = legs.map((i) =>
      Math.sqrt(this.rows.reduce((sum, row) => sum + (row[i] - means[i]) ** 2, 0) / count));
    const score = [...means, ...spread].reduce((sum, value, i) =>
      sum + part.weights[i] * (value - part.mean[i]) / part.scale[i], part.bias);
    this.evidence = clamp(this.evidence + clamp(score / 4, -1, 1) / part.ticks, -1, 1);
    if (this.evidence >= part.up) this.lifted = true;
    else if (this.evidence <= part.down) this.lifted = false;
    return this.lifted;
  }
}

class Temper {
  constructor(modes, random) {
    this.detector = new LiftDetector(modes);
    this.random = random;
    this.reset();
  }

  reset() {
    this.detector.reset();
    this.mood = 'calm';
    this.since = this.nextSound = this.nextKick = 0;
    this.tippedAt = null;
  }

  enter(mood, now) { this.mood = mood; this.since = now; }

  shout(now, low, high) {
    if (now < this.nextSound) return [];
    this.nextSound = now + low + (high - low) * this.random();
    return [['sound']];
  }

  update(state) {
    const now = state.t, commands = [];
    let lifted = this.detector.update(state);
    this.tippedAt = state.fallen ? this.tippedAt ?? now : null;
    if (lifted && state.fallen && now - this.tippedAt > 1) {
      this.detector.reset();
      lifted = false;
    }
    if (lifted && this.mood === 'calm') {
      this.enter('mad', now);
      this.nextSound = now;
      this.nextKick = now + .35;
    } else if (!lifted && this.mood !== 'calm') {
      if (state.policy === 'tantrum') commands.push(['stop']);
      commands.push(['mouth', 0]);
      this.enter('calm', now);
    }
    if (this.mood === 'mad') {
      const age = now - this.since;
      commands.push(['mouth', .5 - .5 * Math.cos(TAU * 3.2 * age)], ...this.shout(now, .5, 1.1));
      if (!state.fallen && now >= this.nextKick) {
        this.nextKick = now + .1;
        commands.push(['kick']);
      }
      if (age > 10) {
        this.enter('sulking', now);
        this.nextSound = now + 2.5;
        commands.push(['mouth', 0]);
      }
    } else if (this.mood === 'sulking') commands.push(...this.shout(now, 2.5, 5));
    return commands;
  }
}

const multiply = (a, b) => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];

// A soft grip on the trunk that carries the duck to where the person's hand is.
class Hand {
  constructor(duck) {
    this.duck = duck;
    this.stiffness = 250;
    this.turnStiffness = 1.5;
    this.offset = [0, 0, 0];
    this.tilt = [0, 0, 0];
    this.holding = false;
  }

  grab() {
    const { data, trunk } = this.duck;
    this.start = [...data.xpos.subarray(3 * trunk, 3 * trunk + 3)];
    this.startQuat = [...data.xquat.subarray(4 * trunk, 4 * trunk + 4)];
    this.offset.fill(0);
    this.tilt.fill(0);
    this.holding = true;
  }

  release() {
    this.holding = false;
    this.duck.data.xfrc_applied.fill(0, 6 * this.duck.trunk, 6 * this.duck.trunk + 6);
  }

  apply() {
    if (!this.holding) return;
    const { data, trunk, mass } = this.duck, force = data.xfrc_applied, k = this.stiffness, kr = this.turnStiffness;
    const c = 2 * Math.sqrt(k * mass), cr = .06 * Math.sqrt(kr), at = 6 * trunk;
    const rotation = data.xmat.subarray(9 * trunk, 9 * trunk + 9), velocity = data.qvel;
    for (let i = 0; i < 3; i++) {
      let push = k * (this.start[i] + this.offset[i] - data.xpos[3 * trunk + i]) - c * velocity[i];
      if (i === 2) push += mass * 9.81 * clamp(this.offset[2] / .01, 0, 1);
      force[at + i] = clamp(push, -25, 25);
    }
    const angle = Math.hypot(...this.tilt), s = angle > 1e-9 ? Math.sin(angle / 2) / angle : 0;
    const goal = multiply([Math.cos(angle / 2), ...this.tilt.map((v) => v * s)], this.startQuat);
    const [w, x, y, z] = data.xquat.subarray(4 * trunk, 4 * trunk + 4);
    const error = multiply(goal, [w, -x, -y, -z]), length = Math.hypot(error[1], error[2], error[3]);
    let turn = 2 * Math.atan2(length, error[0]);
    if (turn > Math.PI) turn -= TAU;
    for (let i = 0; i < 3; i++) {
      const spin = rotation[3 * i] * velocity[3] + rotation[3 * i + 1] * velocity[4] + rotation[3 * i + 2] * velocity[5];
      const torque = length > 1e-12 ? kr * turn * error[1 + i] / length : 0;
      force[at + 3 + i] = clamp(torque - cr * spin, -.6, .6);
    }
  }
}

export class Duck {
  // `mujoco` is the loaded engine; the rest are the files in demo/assets.
  constructor(mujoco, scene, robot, networks, random = Math.random) {
    this.mujoco = mujoco;
    this.model = mujoco.MjModel.from_xml_string(scene);
    this.data = new mujoco.MjData(this.model);
    this.home = robot.home;
    this.motor = robot.motor;
    const values = new Float32Array(networks);
    this.networks = {};
    let at = 0;
    for (const name of robot.networks) {
      this.networks[name] = new Network(robot.layers, values.subarray(at));
      at += this.networks[name].size;
    }
    this.tantrum = new Tantrum(this.networks.stand);
    this.temper = new Temper(robot.detector, random);
    const { model } = this, { mjOBJ_BODY, mjOBJ_GEOM } = mujoco.mjtObj;
    this.body = (name) => mujoco.mj_name2id(model, mjOBJ_BODY.value ?? mjOBJ_BODY, name);
    this.geom = (name) => mujoco.mj_name2id(model, mjOBJ_GEOM.value ?? mjOBJ_GEOM, name);
    this.trunk = this.body('trunk_base');
    this.mass = model.body_subtreemass[this.trunk];
    this.ball = this.body('ball');
    this.ballQ = 7 + JOINTS;
    this.ballV = 6 + JOINTS;
    model.geom_friction[3 * this.geom('ball_geom') + 2] = .02 * .035;  // hard floor
    this.lower = [], this.upper = [];
    for (let i = 0; i < JOINTS; i++) {
      this.lower.push(model.jnt_range[2 * (i + 1)]);
      this.upper.push(model.jnt_range[2 * (i + 1) + 1]);
    }
    this.hand = new Hand(this);
    this.observation = new Float32Array(61);
    this.onSound = () => {};
    this.reset();
  }

  // Put the duck on its feet at (x, y), facing `yaw`.
  reset(x = 0, y = 0, yaw = 0) {
    const { mujoco, model, data } = this;
    const ball = [...data.qpos.subarray(this.ballQ, this.ballQ + 7)];
    mujoco.mj_resetDataKeyframe(model, data, 0);
    if (this.placed) data.qpos.set(ball, this.ballQ);
    this.placed = true;
    data.qpos.set([x, y], 0);
    data.qpos.set([Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], 3);
    this.targetVelocity = [0, 0, 0];
    this.velocity = new Float32Array(3);
    this.headOffset = [0, 0, 0, 0];  // neck pitch, head pitch, yaw, roll
    this.lastAction = new Float32Array(JOINTS);
    this.targets = Float32Array.from(this.home);
    this.queue = Array.from({ length: LAG }, () => this.targets);
    this.smooth = null;
    this.previousSpeed = new Float32Array(JOINTS);
    this.delayedSpeed = new Float32Array(JOINTS);
    this.mouth = 0;
    this.skill = null;
    this.skillLeft = this.skillAsked = 0;
    this.pending = [];
    this.label = 'stand';
    this.tantrum.reset();
    this.temper.reset();
    this.hand.release();
    mujoco.mj_forward(model, data);
  }

  placeBall(x, y) {
    this.data.qpos.set([x, y, .035, 1, 0, 0, 0], this.ballQ);
    this.data.qvel.fill(0, this.ballV, this.ballV + 6);
  }

  get upright() { return this.data.xmat[9 * this.trunk + 8]; }
  get fallen() { return this.upright < .5; }
  get mood() { return this.temper.mood; }
  get pose() {
    const { data, trunk } = this, m = data.xmat;
    return [data.qpos[0], data.qpos[1], Math.atan2(m[9 * trunk + 3], m[9 * trunk])];
  }
  get ballPosition() { return this.data.qpos.subarray(this.ballQ, this.ballQ + 3); }

  setVelocity(forward, left, turn) {
    this.targetVelocity = [clamp(forward, -.4, .4), clamp(left, -.3, .3), clamp(turn, -1, 1)].map(Math.fround);
  }

  serve() {
    const now = this.data.time;
    while (this.pending.length && this.pending[0].at <= now + 1e-9) {
      for (const [what, value] of this.pending.shift().commands) {
        if (what === 'kick' && !this.fallen) {
          this.skillAsked = CHAIN_WINDOW;
          if (!this.skill) { this.skill = 'tantrum'; this.skillLeft = SKILL_SECONDS; }
        } else if (what === 'stop') {
          this.skill = null;
          this.lastAction.fill(0);
          this.setVelocity(0, 0, 0);
        } else if (what === 'mouth') this.mouth = value;
      }
    }
    if (this.skill && this.skillLeft <= 0) {
      if (this.skillAsked > 0) { this.skillLeft = SKILL_SECONDS; this.tantrum.reset(); } else this.skill = null;
    }
    this.skillLeft -= CONTROL_DT;
    this.skillAsked -= CONTROL_DT;
  }

  controlStep() {
    this.serve();
    const { data, observation: obs } = this;
    this.label = this.skill ?? (Math.hypot(...this.targetVelocity) > STANDING_THRESHOLD ? 'walk' : 'stand');
    for (let i = 0; i < 3; i++) this.velocity[i] += .2 * (this.targetVelocity[i] - this.velocity[i]);
    this.mujoco.mj_forward(this.model, data);
    this.delayedSpeed.set(this.previousSpeed);
    this.previousSpeed.set(data.qvel.subarray(6, 6 + JOINTS));
    for (let i = 0; i < 3; i++) {
      obs[i] = data.qvel[3 + i];
      obs[3 + i] = -data.xmat[9 * this.trunk + 6 + i];
      obs[48 + i] = this.velocity[i];
    }
    for (let i = 0; i < JOINTS; i++) {
      obs[6 + i] = data.qpos[7 + i] - this.home[i];
      obs[20 + i] = this.delayedSpeed[i];
      obs[34 + i] = this.lastAction[i];
    }
    for (let i = 0; i < 4; i++) obs[51 + i] = this.headOffset[i];
    if (this.label !== 'walk') obs.fill(0, 48, 61);
    this.lastAction.set((this.skill ? this.tantrum : this.networks[this.label]).act(obs));
    this.targets = new Float32Array(JOINTS);
    for (let i = 0; i < JOINTS; i++)
      this.targets[i] = clamp(this.home[i] + this.lastAction[i], this.lower[i], this.upper[i]);
  }

  // Servo control, motor and load-dependent gear friction (the BAM "M6" model).
  drive() {
    const { data, model, motor: m } = this;
    this.queue.push(this.targets);
    const target = this.queue.shift(), { qpos, qvel, ctrl, qfrc_bias: bias, qfrc_constraint: constraint } = data;
    const type = data.efc_type, id = data.efc_id, efc = data.efc_force, actuator = data.qfrc_actuator;
    const friction = new Float64Array(6 + JOINTS + 6);
    for (let row = 0; row < data.nefc; row++) if (type[row] === FRICTION_ROW) friction[id[row]] += efc[row];
    const first = !this.smooth, reach = m.max_velocity * .005;
    if (first) this.smooth = Float64Array.from(qpos.subarray(7, 7 + JOINTS));
    const loss = model.dof_frictionloss, damping = model.dof_damping;
    for (let i = 0; i < JOINTS; i++) {
      const dof = 6 + i, speed = qvel[dof];
      if (!first) this.smooth[i] = clamp(target[i], this.smooth[i] - reach, this.smooth[i] + reach);
      const error = this.smooth[i] - qpos[7 + i];
      const duty = Math.abs(error) > m.deadband ? clamp(m.error_gain * m.error_gain_ratio * m.kp * error, -1, 1) : 0;
      ctrl[i] = m.kt * m.vin * duty / m.R - m.kt ** 2 * speed / m.R;
      const outside = constraint[dof] - bias[dof] - friction[dof], inside = actuator[dof];
      const slow = Math.exp(-(Math.abs(speed / m.dtheta_stribeck) ** m.alpha));
      let total = m.friction_base + Math.abs(outside * m.load_friction_external - inside * m.load_friction_motor);
      total += slow * (m.friction_stribeck
        + Math.abs(outside * m.load_friction_external_stribeck - inside * m.load_friction_motor_stribeck));
      if (Math.sign(outside) !== Math.sign(inside)) {
        if (Math.abs(outside) < Math.abs(inside)) total += slow * m.load_friction_external_quad * outside ** 2;
        else if (Math.abs(outside) > Math.abs(inside)) total += slow * m.load_friction_motor_quad * inside ** 2;
      }
      loss[dof] = total;
      damping[dof] = m.friction_viscous;
    }
  }

  // One 20 ms control period.
  step() {
    this.controlStep();
    for (let i = 0; i < SUBSTEPS; i++) {
      this.hand.apply();
      this.drive();
      this.mujoco.mj_step(this.model, this.data);
    }
    const { data } = this, m = data.xmat, t = 9 * this.trunk;
    const gravity = [-m[t + 6], -m[t + 7], -m[t + 8]];
    const commands = this.temper.update({
      t: data.time, policy: this.label, targets: this.targets, joints: data.qpos.subarray(7, 7 + JOINTS),
      velocities: data.qvel.subarray(6, 6 + JOINTS), gyro: [...data.qvel.subarray(3, 6)], gravity,
      fallen: gravity[2] > -.5,
    });
    if (commands.some(([what]) => what === 'sound')) this.onSound();
    this.pending.push({ at: data.time + LATENCY * CONTROL_DT, commands });
  }
}
