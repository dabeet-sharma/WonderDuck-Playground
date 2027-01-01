// The skills that need a scene of their own around the duck: a rope, a bar, a gap, a pogo stick,
// a basketball and stairs. Each class runs the routine of that skill's test in
// src/mjlab_microduck/wonderduck/ and knows nothing about the page. tests/stunts.mjs tries them.

import { CONTROL_DT as DT, Duck } from './duck.js';
import { Compass } from './moves.js';

const TAU = 2 * Math.PI;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

class Stunt {
  constructor(mujoco, scene, settings, robot, networks) {
    this.duck = new Duck(mujoco, scene, robot, networks);
    this.duck.feels = false;      // nobody picks it up here
    this.settings = settings;
    this.model = this.duck.model;
    this.data = this.duck.data;
  }

  geoms(...names) { return new Set(names.map(this.duck.geom)); }

  // Every shape of one body.
  shapes(body) {
    const id = this.duck.body(body), all = new Set();
    for (let geom = 0; geom < this.model.ngeom; geom++) if (this.model.geom_bodyid[geom] === id) all.add(geom);
    return all;
  }

  get standing() {
    const { duck } = this, speed = Math.hypot(...this.data.qvel.subarray(duck.v, duck.v + 6));
    return duck.upright > .95 && speed < .5;
  }
}

// A machine turns the rope, since the duck has no arms. The network is told the rope's angle
// and speed, how far the duck has turned, and how far ahead of the rope's axis it stands.
export class JumpRope extends Stunt {
  constructor(...files) {
    super(...files);
    this.rope = this.shapes('rope');
    this.duck.beforePhysics = (substep) => this.turnRope(substep);
    this.reset();
  }

  reset() {
    const { park, ropeQ } = this.settings;
    this.duck.reset();
    Object.assign(this, { angle: park, speed: 0, wanted: 0, left: 0, skips: 0, touched: false, since: null, calm: 0 });
    this.data.qpos[ropeQ] = park;
    this.duck.mujoco.mj_forward(this.model, this.data);
  }

  get turning() { return this.left > 0 || this.speed > 0; }
  get skipping() { return this.duck.move !== null; }

  // Starts the rope, to pass under the duck `passes` times at `turns` a second.
  start(passes, turns = this.settings.turns) {
    if (this.turning || this.skipping || this.duck.label !== 'stand') return;
    this.wanted = TAU * turns;
    this.left = passes;
    this.touched = false;
    this.skips = this.calm = 0;
    this.since = 0;
    let compass, seen = 0, wait = 0;
    const places = [];
    this.duck.begin({
      net: 'jump-rope', steps: Infinity,
      observe: (obs) => {
        if (compass) compass.update(obs.subarray(0, 3));
        else compass = new Compass(obs.subarray(3, 6));
        // The depth sensor in the head looks 12 times a second and is a step late.
        places.unshift(this.data.qpos[this.duck.q]);
        if (wait-- <= 0) { seen = places[Math.min(1, places.length - 1)]; wait = this.settings.look - 1; }
        obs[48] = clamp(seen * this.settings.placeScale, -1.5, 1.5);
        obs[55] = Math.sin(this.angle);
        obs[56] = compass.turned;
        obs[57] = Math.cos(this.angle);
        obs[59] = this.speed * this.settings.speedScale;
      },
    });
  }

  // The rope keeps its speed whatever it meets. It speeds up, turns, and parks behind the duck.
  turnRope(substep) {
    const { park, speedUp, ropeQ, ropeV } = this.settings;
    if (substep === 0) {
      this.from = this.angle;
      const toGo = Math.max(park - this.angle, 0);
      const slower = toGo < .02 ? 0 : Math.min(this.speed, Math.max(6 * toGo, .3));
      this.speed = this.left > 0 ? Math.min(this.speed + speedUp * DT, this.wanted) : slower;
      this.angle += this.speed * DT;
      if (this.angle >= TAU) {
        this.angle -= TAU;
        if (this.left > 0) { this.left--; this.passed = true; }
      }
    }
    this.data.qpos[ropeQ] = this.from + substep * DT / 4 * this.speed;
    this.data.qvel[ropeV] = this.speed;
  }

  step() {
    const { duck } = this;
    this.passed = false;
    duck.step();
    if (this.since !== null) this.since++;
    this.touched ||= this.turning && duck.touches(this.rope);
    // A pass counts once the rope is on its way up behind the duck without having touched it.
    if (this.passed && !this.touched && this.since > 10) this.skips++;
    if (this.skipping && !this.turning && this.since > 5 && ++this.calm >= this.settings.settle) duck.finish();
    if (this.skipping && (this.touched || duck.upright < .7)) {   // tripped: stop the rope where it is
      duck.finish();
      this.left = this.speed = 0;
    }
  }
}

// Walks up to a bar, folds itself up, goes under and stands up again behind it.
export class Limbo extends Stunt {
  constructor(...files) {
    super(...files);
    this.bar = this.geoms('limbo_bar');
    this.barBody = this.duck.body('limbo_bar');
    this.reset(this.settings.heights[0]);
  }

  // `height` is that of the bar's lower edge, in metres.
  reset(height = this.height) {
    const { start, radius, tall } = this.settings;
    this.height = height;
    this.model.body_pos[3 * this.barBody + 2] = height + radius;
    this.duck.reset();
    Object.assign(this, { time: 0, allowed: tall, stopped: null, touched: false, done: false });
    this.model.body_pos[3 * this.barBody] = start;
    this.duck.mujoco.mj_forward(this.model, this.data);
  }

  step() {
    const { duck } = this, { start, behind, ahead, past, margin, hold, settle, tall, rate, speed, scale } = this.settings;
    const [x, y, yaw] = duck.pose, distance = start - x, now = this.time;
    if (this.stopped === null && distance < -behind) this.stopped = now;
    const mine = now >= hold && (this.stopped === null || now < this.stopped + settle), going = mine && this.stopped === null;
    if (mine) {
      // Folding up takes a moment, so it starts early.
      const bar = this.height - margin, from = ahead + (tall - bar) / rate * speed;
      const goal = distance > -past && distance < from ? bar : tall;
      this.allowed += clamp(goal - this.allowed, -rate * DT, rate * DT);
      if (!duck.move) duck.begin({ net: 'limbo', steps: Infinity, observe: (obs) => {
        obs.set(duck.velocity, 48);
        obs[55] = (tall - this.allowed) * scale;
      } });
    } else if (duck.move) duck.finish();
    duck.setVelocity(going ? speed : 0, 0, going ? clamp(2 * (-Math.atan(y / .3) - yaw), -.6, .6) : 0);
    duck.step();
    this.touched ||= duck.touches(this.bar);
    this.time += DT;
    this.done = this.stopped !== null && now > this.stopped + settle + 1;
  }

  get passed() { return this.done && !this.touched && this.standing; }
}

// Runs up to a gap and leaps over it. The running network runs; near the gap the jump network
// has the joints for 1.4 s. Both are told how far away the gap is and how wide.
export class LongJump extends Stunt {
  constructor(...files) {
    super(...files);
    this.far = this.duck.body('far_side');
    this.pit = this.geoms('ground');
    this.duck.tell = (obs, label) => this.tell(obs, label);
    this.reset(this.settings.first);
  }

  reset(width = this.width) {
    this.width = width;
    this.model.body_pos[3 * this.far] = this.settings.runUp + width;
    this.duck.reset();
    Object.assign(this, { count: 0, begin: Infinity, crossed: null, trench: false, fell: false, done: false, going: false });
  }

  go() { this.going = true; }

  get distance() { return this.settings.runUp - this.data.qpos[this.duck.q]; }

  tell(obs, label) {
    if (label !== 'run' && label !== 'long-jump') return;
    const { margin, ahead, behind, widthScale, takeover, bestStart, halfStep } = this.settings;
    const there = this.distance + this.width > -.3, seen = there ? this.distance - margin : Infinity;
    obs[55] = clamp(seen, behind, ahead);
    obs[57] = seen < ahead ? this.width * widthScale : 0;
    // Where the feet should fall, as a wave with the length of a step.
    const middle = seen + this.width / 2, before = middle < takeover && middle > bestStart - halfStep;
    const angle = before ? (middle - bestStart) * Math.PI / halfStep : 0;
    obs[51] = before ? Math.sin(angle) : 0;
    obs[52] = before ? Math.cos(angle) : 0;
  }

  step() {
    const { duck } = this, { margin, takeover, skill, speed, stop, depth, runUp } = this.settings;
    const [, y, yaw] = duck.pose, { distance } = this;
    if (this.going) {
      if (distance - margin + this.width / 2 < takeover && this.begin === Infinity) {
        this.begin = this.count;
        duck.begin({ net: 'long-jump', steps: skill, observe: (obs) => obs.set(duck.velocity, 48) });
      }
      if (this.crossed === null && distance + this.width < -.5) {
        this.crossed = this.count;
        duck.jog = 0;               // the test stops it with the running network alone
        duck.coast = stop * DT;
      }
      const running = this.crossed === null;
      duck.setVelocity(running ? speed : 0, 0, running ? clamp(2 * (-Math.atan(y / .8) - yaw), -1, 1) : 0, 'run');
      if (!running) duck.jog = 0;
      this.count++;
    }
    duck.step();
    this.trench ||= duck.touches(this.pit);
    this.fell ||= duck.upright < .5 || duck.height < depth + .05;
    // Judged once it stands still, or 2 s after it should have.
    const since = this.count - this.crossed - stop;
    const over = this.crossed !== null && since > 50 && (this.standing || since > 150);
    this.done = over || (this.fell || this.trench) && (this.sunk = (this.sunk ?? 0) + 1) > 60;
    if (!this.fell && !this.trench) this.sunk = 0;
    this.x = this.data.qpos[duck.q] - runUp;
  }

  get cleared() { return this.done && this.crossed !== null && !this.trench && !this.fell && this.standing; }
}

// Its feet are strapped to the pegs of a pogo stick. One network holds it still, the other bounces.
export class Pogo extends Stunt {
  constructor(...files) {
    super(...files);
    this.tip = this.geoms(this.settings.tip);
    this.reset();
  }

  reset() {
    this.duck.reset();
    Object.assign(this, { bouncing: false, asked: null, hops: 0, air: false, peak: 0, top: 0, fell: false });
    this.rest = this.duck.height;
    this.duck.begin({ net: 'pogo-still', steps: Infinity });
  }

  // Bounce, or stop at the next moment that it is upright.
  set bounce(on) {
    if (this.fell || on === this.bouncing && this.asked === null) return;
    if (on) {
      this.asked = null;
      if (!this.bouncing) this.duck.begin({ net: 'pogo', steps: Infinity });
      this.bouncing = true;
    } else if (this.bouncing && this.asked === null) this.asked = 0;
  }

  get stopping() { return this.asked !== null; }

  step() {
    const { duck } = this, { upright, patience } = this.settings;
    if (this.asked !== null) {
      // It settles for a little more lean with every second that it has waited.
      const [x, y, z] = duck.observation.subarray(3, 6), enough = Math.cos((upright + patience * this.asked) * Math.PI / 180);
      if (-z > enough * Math.hypot(x, y, z)) {
        duck.begin({ net: 'pogo-still', steps: Infinity });
        this.bouncing = false;
        this.asked = null;
      } else this.asked += DT;
    }
    duck.step();
    const air = !duck.touches(this.tip), height = duck.height - this.rest;
    if (air) this.peak = Math.max(this.peak, height);
    else if (this.air) { this.hops++; this.top = this.peak; this.peak = 0; }
    this.air = air;
    if (!this.fell && duck.upright < .6) {
      this.fell = true;
      duck.finish();
    }
  }
}

// Stands on a basketball and rolls it where it is told. A second network steps down.
export class Basketball extends Stunt {
  constructor(...files) {
    super(...files);
    this.ball = this.duck.body('ball');
    this.reset();
  }

  reset() {
    const { duck } = this;
    duck.reset();
    Object.assign(this, { time: 0, state: 'on', path: 0 });
    duck.begin({ net: 'basketball-steer', steps: Infinity, observe: (obs) => obs.set(duck.velocity, 48) });
  }

  get ballPlace() { return this.data.xpos.subarray(3 * this.ball, 3 * this.ball + 3); }

  // Step down from the ball: 1.5 s of the second network, then Hiwonder's standing network.
  getOff() {
    if (this.state !== 'on') return;
    this.state = 'off';
    this.duck.begin({ net: 'basketball-down', steps: this.settings.down, observe: (obs, step) => { obs[48] = step * DT; } });
  }

  // Forward and left in m/s, turn in rad/s. Training went up to 0.15, 0.10 and 0.5.
  step(forward = 0, left = 0, turn = 0) {
    const { duck } = this, on = this.state === 'on', before = [...this.ballPlace];
    duck.setVelocity(on ? clamp(forward, -.15, .15) : 0, on ? clamp(left, -.1, .1) : 0, on ? clamp(turn, -.5, .5) : 0);
    duck.step();
    if (on) {
      this.time += DT;
      this.path += Math.hypot(this.ballPlace[0] - before[0], this.ballPlace[1] - before[1]);
      if (duck.height < 2 * this.settings.radius - .02 || duck.upright < .5) {
        this.state = 'fell';
        duck.finish();
      }
    }
  }
}

// Walks up a flight of steps without seeing them, steered like the walk.
export class Stairs extends Stunt {
  constructor(...files) {
    super(...files);
    this.reset();
  }

  reset() {
    this.duck.reset(-.1, 0, 0);
    Object.assign(this, { fell: false, out: false, highest: 0 });
  }

  // The tread the duck's middle is over: 0 on the floor, `steps` on the landing.
  get tread() {
    const { firstRiser, tread, steps } = this.settings;
    return clamp(Math.floor((this.data.qpos[this.duck.q] - firstRiser) / tread) + 1, 0, steps);
  }

  get top() { return this.highest >= this.settings.steps; }

  step(forward = 0, turn = 0) {
    const { duck } = this, { start, half, end, rise } = this.settings;
    duck.setVelocity(clamp(forward, 0, .22), 0, clamp(turn, -.6, .6), 'stairs');
    duck.step();
    const [x, y] = duck.pose, floor = this.tread * rise;
    this.fell ||= duck.upright < .55;
    this.out ||= Math.abs(y) > half - .08 || x < start + .1 || x > end - .1;
    if (!this.fell && duck.upright > .9 && duck.height - floor > .08) this.highest = Math.max(this.highest, this.tread);
  }
}

// Walks along a beam 5 cm wide. It is told how far it is off the middle and how far it has turned.
export class Beam extends Stunt {
  constructor(...files) {
    super(...files);
    this.floor = this.geoms('ground');
    this.reset();
  }

  reset() {
    const { duck } = this;
    duck.reset();
    // The beam network also stands: Hiwonder's standing network would put the feet too far apart.
    duck.begin({ net: 'balance-beam', steps: Infinity, observe: (obs) => obs.set(duck.velocity, 48) });
    Object.assign(this, { fell: false, arrived: false, count: 0 });
  }

  get x() { return this.data.qpos[this.duck.q]; }

  // `go` walks; it stops by itself 12 cm before the end.
  step(go = true) {
    const { duck } = this, { finish, speed, sideGain, turnGain } = this.settings;
    const [x, y, yaw] = duck.pose;
    this.arrived ||= x >= finish;
    duck.setVelocity(go && !this.arrived && !this.fell ? speed : 0, clamp(-sideGain * y, -.3, .3), clamp(-turnGain * yaw, -1, 1));
    duck.step();
    this.fell ||= duck.upright < .5 || duck.touches(this.floor);
    this.count++;
  }

  get done() { return this.arrived && !this.fell && this.standing; }
}
