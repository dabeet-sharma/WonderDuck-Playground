// The simulated WonderDuck: physics, motors, networks, lift detector and temper.
//
// This follows src/mjlab_microduck/wonderduck/picked_up/ (simulate.py, reaction.py,
// tantrum.py) step for step. demo/tests/compare.mjs checks that both give the same motion.

import { MOVES } from './moves.js';
import { Servos } from './servos.js';

export const CONTROL_DT = .02;
const SUBSTEPS = 4;
const JOINTS = 14;
const LAG = 4;                 // physics steps between a command and the motor
const LATENCY = 2;             // control steps between the temper and the robot
const SKILL_SECONDS = .8, CHAIN_WINDOW = .15;
// Networks that take the walking network's place, with the seconds each needs to come to a stop.
const GAITS = { run: 1, moonwalk: 1.5 };
const JOG = .5, JOG_SECONDS = 1;  // m/s, s
const QUICK = 'tantrum', CAREFUL = 'tantrum_careful';
const STANDING_THRESHOLD = .05;
const TAU = 2 * Math.PI;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

// The authored kicking motion with its landing reflex; see tantrum.py for the reasons.
// The careful kind, for a duck that was walking, first stands and feels for the floor.
const L_HIP = 2, L_KNEE = 3, L_ANKLE = 4, NECK = 5, YAW = 7, ROLL = 8, R_HIP = 11, R_KNEE = 12, R_ANKLE = 13;
const MARK = Math.fround(.01), SPREAD = Math.fround(.15);
class Tantrum {
  constructor(standing, careful) {
    this.standing = standing;
    this.careful = careful;
    this.reset();
  }

  reset() { this.timer = this.settle = 0; }

  act(obs) {
    const last = (joint) => obs[34 + joint], position = (joint) => obs[6 + joint], { timer } = this;
    const phase = [last(L_HIP) / .42 + .02, last(L_KNEE) / .5, last(YAW) / .55 + .02, last(ROLL) / .16];
    const turned = [];
    for (const [start, hz] of [[0, 2.5], [2, 1.7]]) {
      const radius = Math.sqrt(phase[start] ** 2 + phase[start + 1] ** 2 + 1e-6);
      const gain = Math.min(radius + .14, 1) / radius;
      const x = phase[start] * gain, y = phase[start + 1] * gain, angle = TAU * hz / 50;
      turned.push(x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle));
    }
    const knees = .5 * (last(L_KNEE) - position(L_KNEE)) - .5 * (last(R_KNEE) - position(R_KNEE));
    // The head's last roll says what the legs were being used for.
    const centred = Math.abs(last(YAW)) < 1e-6, marked = (roll) => centred && Math.abs(last(ROLL) - roll) < 1e-6;
    const arriving = marked(MARK), waiting = marked(-MARK), probing = marked(2 * MARK);
    const kicked = Math.abs(last(L_HIP) - last(R_HIP)) < 1e-4 && Math.abs(last(1) + SPREAD) < 1e-4;
    const begun = kicked || waiting, fresh = !(begun || arriving || probing);
    const stillArriving = arriving && timer < 9.5, probeStarts = arriving && !stillArriving;
    const stillProbing = probing && timer < 13.5, holding = probeStarts || stillProbing;
    const refused = probing && !stillProbing && knees < -.055;
    const enters = fresh && this.careful, opening = enters || stillArriving, notYet = opening || holding;
    const pressed = knees < (kicked ? -.02 : -.045) && !(kicked && this.settle > 0);
    const loaded = pressed && begun;
    const less = (timer > .5 ? timer : 20) - 1;
    const kicking = !loaded && !(waiting && less > .5) && !(notYet || refused);
    const action = new Float32Array(JOINTS);
    if (kicking) {
      const [a, b, c, d] = turned;
      action[1] = -SPREAD; action[10] = SPREAD;
      action[L_HIP] = action[R_HIP] = .42 * a;
      action[L_KNEE] = action[R_KNEE] = .5 * b;
      action[L_ANKLE] = action[R_ANKLE] = .25 * b;
      action[NECK] = .12 * a; action[YAW] = .55 * c; action[ROLL] = .16 * d;
    } else if (holding) action[ROLL] = 2 * MARK;
    else {
      action.set(this.standing.act(obs));
      action[YAW] = 0;
      action[ROLL] = opening ? MARK : -MARK;
    }
    this.timer = notYet ? (enters || probeStarts ? 1 : timer + 1) : kicking ? 0 : waiting ? Math.max(less, loaded ? 9 : 1) : 20;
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
    // Only standing, walking and kicking can be read; in a run or a flip both feet leave the ground anyway.
    const mode = { stand: 'stand', walk: 'walk', [QUICK]: QUICK, [CAREFUL]: QUICK }[state.policy] ?? null;
    if (mode !== this.mode) {
      this.mode = mode;
      this.rows = [];
      this.evidence = 0;
    }
    if (!mode || state.fallen) {
      this.rows = [];
      this.evidence = 0;
      return this.lifted;
    }
    const part = this.modes[mode];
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
    this.tippedAt = this.stoodSince = null;
    this.skill = CAREFUL;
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
    if (!lifted && this.mood === 'mad' && this.skill === CAREFUL && now - this.since < .9) {
      // Its legs stand and then hold still at first, which says nothing about a lift.
      lifted = this.detector.lifted = true;
      this.detector.evidence = 1;
    }
    const kicks = state.policy === QUICK || state.policy === CAREFUL;
    if (state.policy === 'stand') this.stoodSince ??= now;
    else if (!kicks) this.stoodSince = null;
    if (lifted && this.mood === 'calm') {
      this.enter('mad', now);
      // A mistaken tantrum trips a duck that walks, so only one that stood for a second kicks at once.
      this.skill = this.stoodSince !== null && now - this.stoodSince >= 1 ? QUICK : CAREFUL;
      this.nextSound = now;
      this.nextKick = now + (this.skill === QUICK ? .35 : .1);
    } else if (!lifted && this.mood !== 'calm') {
      if (kicks) commands.push(['stop']);
      commands.push(['mouth', 0]);
      this.enter('calm', now);
    }
    if (this.mood === 'mad') {
      const age = now - this.since;
      commands.push(['mouth', .5 - .5 * Math.cos(TAU * 3.2 * age)], ...this.shout(now, .5, 1.1));
      if (!state.fallen && now >= this.nextKick) {
        this.nextKick = now + .1;
        commands.push(['kick', this.skill]);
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
    const rotation = data.xmat.subarray(9 * trunk, 9 * trunk + 9);
    const velocity = data.qvel.subarray(this.duck.v, this.duck.v + 6);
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
  // `mujoco` is the loaded engine, `scene` and `robot` are files from demo/assets, and `networks`
  // holds the networks by name. More can be added to it later.
  constructor(mujoco, scene, robot, networks, random = Math.random) {
    this.mujoco = mujoco;
    this.model = mujoco.MjModel.from_xml_string(scene);
    this.data = new mujoco.MjData(this.model);
    this.home = robot.home;
    this.robot = robot;
    this.networks = networks;
    const { model } = this, { mjOBJ_BODY, mjOBJ_GEOM } = mujoco.mjtObj;
    this.body = (name) => mujoco.mj_name2id(model, mjOBJ_BODY.value ?? mjOBJ_BODY, name);
    this.geom = (name) => mujoco.mj_name2id(model, mjOBJ_GEOM.value ?? mjOBJ_GEOM, name);
    this.id = (kind, name) => mujoco.mj_name2id(model, mujoco.mjtObj[kind].value ?? mujoco.mjtObj[kind], name);
    this.riders = [this];       // so that ride-view.js can draw it
    this.prefix = '';
    this.trunk = this.body('trunk_base');
    // Where the duck's own numbers start. Its 14 joints follow the trunk's.
    const root = model.body_jntadr[this.trunk];
    this.q = model.jnt_qposadr[root];
    this.v = model.jnt_dofadr[root];
    this.servos = new Servos(model, this.data, robot.motor,
      robot.joints.map((_, i) => ({ q: this.q + 7 + i, dof: this.v + 6 + i, ctrl: i })));
    this.tantrums = { [QUICK]: new Tantrum(networks.stand, false), [CAREFUL]: new Tantrum(networks.stand, true) };
    this.temper = new Temper(robot.detector, random);
    this.feels = true;          // whether it minds being picked up
    this.mass = model.body_subtreemass[this.trunk];
    this.feet = ['left_foot_collision', 'right_foot_collision'].map(this.geom);
    this.ball = this.geom('ball_geom') >= 0 ? this.body('ball') : -1;   // the soccer ball, in the garden
    if (this.ball >= 0) {
      const joint = model.body_jntadr[this.ball];
      this.ballQ = model.jnt_qposadr[joint];
      this.ballV = model.jnt_dofadr[joint];
      model.geom_friction[3 * this.geom('ball_geom') + 2] = .02 * .035;  // hard floor
    }
    this.furniture = ['goal_post_right', 'goal_post_left', 'goal_bar', 'goal_net_back', 'goal_net_right', 'goal_net_left']
      .map(this.geom).filter((geom) => geom >= 0);
    this.lower = [], this.upper = [];
    for (let i = 0; i < JOINTS; i++) {
      this.lower.push(model.jnt_range[2 * (root + 1 + i)]);
      this.upper.push(model.jnt_range[2 * (root + 1 + i) + 1]);
    }
    this.hand = new Hand(this);
    this.observation = new Float32Array(61);
    this.onSound = () => {};
    this.beforePhysics = null;  // called before each of the four physics steps of a control step
    this.tell = null;           // called with the network's 61 inputs and its name, to fill in more
    this.reset();
  }

  // Whether the goal is there to bump into.
  set pitch(on) {
    for (const geom of this.furniture) this.model.geom_contype[geom] = this.model.geom_conaffinity[geom] = on ? 1 : 0;
  }

  // Whether the floor resists a foot that twists on the spot. The pirouette was trained with that.
  set grip(on) {
    for (const foot of this.feet) this.model.geom_condim[foot] = on ? 4 : 3;
  }

  // Starts a trained move from moves.js, such as 'flip', if the duck stands ready for it.
  perform(name) {
    if (this.skill || this.move || this.label !== 'stand' || this.upright < .97 || this.hand.holding || this.mood !== 'calm') return false;
    this.begin(MOVES[name]());
    return true;
  }

  // Hands the joints to a move: { net, steps, begin, observe, then }.
  begin(move) {
    this.move = move;
    this.moveStep = 0;
    this.networks[move.net].reset();
    move.begin?.(this);
  }

  // Ends a move that has no end of its own, such as the headstand.
  finish() {
    const then = this.move?.then;
    if (then) this.begin(then());
    else this.move = null;
  }

  // Put the duck on its feet at (x, y), facing `yaw`.
  reset(x = 0, y = 0, yaw = 0) {
    const { mujoco, model, data, q } = this;
    const ball = this.ball >= 0 && [...data.qpos.subarray(this.ballQ, this.ballQ + 7)];
    mujoco.mj_resetDataKeyframe(model, data, 0);
    if (ball && this.placed) data.qpos.set(ball, this.ballQ);
    this.placed = true;
    data.qpos.set([x, y], q);
    data.qpos.set([Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], q + 3);
    this.targetVelocity = [0, 0, 0];
    this.velocity = new Float32Array(3);
    this.gait = 'walk';
    this.coasting = null;
    this.coast = this.jog = this.quiet = 0;
    this.headOffset = [0, 0, 0, 0];  // neck pitch, head pitch, yaw, roll
    this.lastAction = new Float32Array(JOINTS);
    this.targets = Float32Array.from(this.home);
    this.queue = Array.from({ length: LAG }, () => this.targets);
    this.servos.reset();
    this.previousSpeed = new Float32Array(JOINTS);
    this.delayedSpeed = new Float32Array(JOINTS);
    this.mouth = 0;
    this.skill = this.move = null;
    this.skillLeft = this.skillAsked = this.moveStep = 0;
    this.pending = [];
    this.label = 'stand';
    for (const tantrum of Object.values(this.tantrums)) tantrum.reset();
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
  get height() { return this.data.qpos[this.q + 2]; }
  get pose() {
    const { data, trunk, q } = this, m = data.xmat;
    return [data.qpos[q], data.qpos[q + 1], Math.atan2(m[9 * trunk + 3], m[9 * trunk])];
  }
  get ballPosition() { return this.data.qpos.subarray(this.ballQ, this.ballQ + 3); }

  // Whether anything touches one of the geoms in the set `geoms` now.
  touches(geoms) {
    const { contact, ncon } = this.data;
    let found = false;
    for (let i = 0; i < ncon && !found; i++) {
      const one = contact.get(i);
      found = geoms.has(one.geom1) || geoms.has(one.geom2);
      one.delete?.();
    }
    return found;
  }

  // `gait` is 'walk', or a network that takes its place: 'run' only goes forward, 'moonwalk' only backward.
  setVelocity(forward, left, turn, gait = 'walk') {
    if (gait === 'run' && (forward < 0 || left) || gait === 'moonwalk' && forward > 0 || !this.networks[gait]) gait = 'walk';
    this.gait = gait;
    this.targetVelocity = [clamp(forward, -.4, gait === 'run' ? 1.6 : .4), clamp(left, -.3, .3), clamp(turn, -1, 1)].map(Math.fround);
  }

  serve() {
    const now = this.data.time;
    while (this.pending.length && this.pending[0].at <= now + 1e-9) {
      for (const [what, value] of this.pending.shift().commands) {
        if (what === 'kick' && !this.fallen) {
          this.skillAsked = CHAIN_WINDOW;
          if (!this.skill) { this.skill = value; this.skillLeft = SKILL_SECONDS; this.move = null; }
        } else if (what === 'stop') {
          this.skill = null;
          this.lastAction.fill(0);
          this.setVelocity(0, 0, 0);
        } else if (what === 'mouth') this.mouth = value;
      }
    }
    if (this.skill && this.skillLeft <= 0) {
      if (this.skillAsked > 0) { this.skillLeft = SKILL_SECONDS; this.tantrums[this.skill].reset(); } else this.skill = null;
    }
    this.skillLeft -= CONTROL_DT;
    this.skillAsked -= CONTROL_DT;
  }

  controlStep() {
    this.serve();
    const { data, observation: obs, q, v } = this;
    if (this.move && this.moveStep >= this.move.steps) this.finish();
    // A halt straight from a sprint can trip the duck, so the stop begins with a jog.
    const sprinting = this.gait === 'run' && this.targetVelocity[0] > JOG;
    if (sprinting) this.jog = JOG_SECONDS;
    else if (this.jog > 0) this.jog -= CONTROL_DT;
    const want = this.jog > 0 && !sprinting ? [JOG, 0, 0] : this.targetVelocity;
    const moving = Math.hypot(...want) > STANDING_THRESHOLD, pace = want === this.targetVelocity ? this.gait : 'run';
    let gait = pace;
    if (moving) { this.coasting = pace; this.coast = GAITS[pace] ?? 0; }
    else {
      this.coast = Math.max(0, this.coast - CONTROL_DT);
      gait = this.coast ? this.coasting : 'stand';
    }
    const { move } = this;
    this.label = this.skill ?? move?.net ?? gait;
    for (let i = 0; i < 3; i++) this.velocity[i] += .2 * (want[i] - this.velocity[i]);
    this.mujoco.mj_forward(this.model, data);
    this.delayedSpeed.set(this.previousSpeed);
    this.previousSpeed.set(data.qvel.subarray(v + 6, v + 6 + JOINTS));
    for (let i = 0; i < 3; i++) {
      obs[i] = data.qvel[v + 3 + i];
      obs[3 + i] = -data.xmat[9 * this.trunk + 6 + i];
      obs[48 + i] = this.velocity[i];
    }
    // Each network counts joint angles and actions from its own copy of the home pose.
    const network = this.skill ? this.tantrums[this.skill] : this.networks[this.label];
    const { reference, clip } = this.skill ? this.networks.stand : network;
    for (let i = 0; i < JOINTS; i++) {
      obs[6 + i] = Math.fround(data.qpos[q + 7 + i]) - reference[i];
      obs[20 + i] = this.delayedSpeed[i];
      obs[34 + i] = this.lastAction[i];
    }
    for (let i = 0; i < 4; i++) obs[51 + i] = this.headOffset[i];
    obs.fill(0, 55, 61);
    if (this.skill || move || gait === 'stand') obs.fill(0, 48, 55);
    else if (gait !== 'walk') obs.fill(0, 51, 55);
    if (move && !this.skill) move.observe?.(obs, this.moveStep, this);
    if (move && !this.skill) this.moveStep++;
    this.tell?.(obs, this.label);
    this.lastAction.set(network.act(obs));
    this.targets = new Float32Array(JOINTS);
    for (let i = 0; i < JOINTS; i++) {
      const target = reference[i] + this.lastAction[i];
      this.targets[i] = clip ? clamp(target, this.lower[i], this.upper[i]) : target;
    }
  }

  drive() {
    this.queue.push(this.targets);
    this.servos.drive(this.queue.shift());
  }

  // One 20 ms control period.
  step() {
    this.controlStep();
    for (let i = 0; i < SUBSTEPS; i++) {
      this.hand.apply();
      this.beforePhysics?.(i);
      this.drive();
      this.mujoco.mj_step(this.model, this.data);
    }
    const { data, q, v } = this, m = data.xmat, t = 9 * this.trunk;
    const gravity = [-m[t + 6], -m[t + 7], -m[t + 8]];
    // Getting up after a move, its feet are in the air for a moment. That is not a lift.
    if (this.move) this.quiet = 50;
    else if (this.quiet > 0) this.quiet = this.upright > .95 ? this.quiet - 1 : 50;
    if (this.quiet > 0) this.temper.detector.reset();
    if (!this.feels || this.quiet > 0 && this.mood === 'calm') return;
    const commands = this.temper.update({
      t: data.time, policy: this.label, targets: this.targets, joints: data.qpos.subarray(q + 7, q + 7 + JOINTS),
      velocities: data.qvel.subarray(v + 6, v + 6 + JOINTS), gyro: [...data.qvel.subarray(v + 3, v + 6)], gravity,
      fallen: gravity[2] > -.5,
    });
    if (commands.some(([what]) => what === 'sound')) this.onSound();
    this.pending.push({ at: data.time + LATENCY * CONTROL_DT, commands });
  }
}
