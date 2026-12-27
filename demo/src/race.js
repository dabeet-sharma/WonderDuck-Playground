// Drives the karts, by hand or by itself, and keeps count of the laps.
// The steering follows src/mjlab_microduck/wonderduck/kart/driver.py with exact positions in place of its camera.

import { Track } from './kart.js';

const DT = .02;
const HALF_TRACK = .0682, REAR_AXLE = -.055;
// Steady speed of a wheel against how far the foot is told to push, measured in the simulator.
const PEDAL = [.27, .4, .5, .6, .7, .8, .9, 1], SPEED = [0, .1, .25, .38, .51, .6, .7, .74], TOP = .74;
const CORNER = .55;            // sideways acceleration allowed, m/s^2
const SPREAD = 2.5;            // the faster wheel drags the slower one along, so ask for this much more difference
const TURN_GAIN = .8, TURN_MEMORY = 1.5;
const STEP = .05;              // between points of the resampled lanes
const PASS_RANGE = .75;        // change lanes when a slower kart is this close
const PLAYER_TURN = 1.5;       // rad/s
const GRID = .6;               // from the starting karts to the line
export const LAPS = 3;
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function pedal(speed) {
  const i = clamp(SPEED.findIndex((value) => value > speed) - 1, 0, SPEED.length - 2);
  if (speed >= TOP) return 1;
  return PEDAL[i] + (PEDAL[i + 1] - PEDAL[i]) * (speed - SPEED[i]) / (SPEED[i + 1] - SPEED[i]);
}

// Turns a speed and a turn into two pedals, and corrects them with the gyro.
class Feet {
  constructor() { this.windup = 0; }

  push(kart, speed, turn) {
    const error = turn - kart.yawRate;
    this.windup = clamp(this.windup + error * TURN_MEMORY * DT, -1, 1);
    const half = SPREAD * HALF_TRACK * (turn + TURN_GAIN * error + this.windup);
    kart.wanted = [speed - half, speed + half].map((wheel) => pedal(clamp(wheel, 0, TOP)));
  }
}

class Lane {
  constructor(track) {
    this.track = track;
    this.count = Math.round(track.length / STEP);
    this.points = Array.from({ length: this.count }, (_, i) => track.at(i * track.length / this.count));
    this.bend = this.points.map((_, i) => {
      const [a, b, c] = [0, 4, 8].map((n) => this.point(i + n));
      const area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
      return Math.abs(2 * area) / (Math.hypot(b[0] - a[0], b[1] - a[1]) * Math.hypot(c[0] - b[0], c[1] - b[1])
        * Math.hypot(c[0] - a[0], c[1] - a[1]));
    });
  }

  point(i) { return this.points[((i % this.count) + this.count) % this.count]; }
  index(along) { return Math.floor(along / this.track.length * this.count); }
}

// The duck that drives itself: follows a lane, brakes for corners, and changes lanes to overtake.
export class SelfDriver {
  constructor(lanes, pace = 1, lane = 0) {
    Object.assign(this, { lanes, pace, lane });
    this.feet = new Feet();
    this.changed = -Infinity;
  }

  // `gap` is how far the other kart is ahead (behind if negative), `beside` how far it is to the right of the home lane.
  drive(kart, now, other) {
    let limit = Infinity;
    const settled = now - this.changed > 1.5, { gap } = other;
    const inLane = (lane) => Math.abs(other.beside - lane * other.laneGap) < .17;
    const free = !inLane(1 - this.lane) || gap > PASS_RANGE || gap < -.4;
    if (gap > 0 && gap < PASS_RANGE && inLane(this.lane)) {
      if (settled && free && (other.speed < .93 * this.pace * TOP || gap < .5)) this.change(now);
      else if (gap < .45) limit = .85 * Math.max(other.speed, 0);
    } else if (this.lane && settled && free && (gap < -.45 || gap > 1.1)) this.change(now);

    const lane = this.lanes[this.lane], [x, y, yaw] = kart.pose, speed = Math.max(kart.speed, 0);
    const axle = [x + REAR_AXLE * Math.cos(yaw), y + REAR_AXLE * Math.sin(yaw)];
    const reach = .2 - REAR_AXLE + .28 * speed + (now - this.changed < 1 ? .12 : 0);
    const first = lane.index(lane.track.locate([x, y])[0]);
    let target;
    for (let i = first; i < first + 24; i++) {
      target = lane.point(i);
      if (Math.hypot(target[0] - axle[0], target[1] - axle[1]) >= reach) break;
    }
    const dx = target[0] - axle[0], dy = target[1] - axle[1], left = Math.cos(yaw) * dy - Math.sin(yaw) * dx;
    const kappa = clamp(2 * left / Math.max(dx * dx + dy * dy, .01), -5, 5);
    let bend = Math.max(Math.abs(kappa), .1);
    for (let i = first; i < first + 16; i++) bend = Math.max(bend, lane.bend[i % lane.count]);
    const wanted = Math.min(limit, TOP * this.pace, this.pace * Math.sqrt(CORNER / bend), .97 * TOP / (1 + bend * HALF_TRACK));
    this.feet.push(kart, wanted, Math.max(speed, .1) * kappa);
    const ahead = lane.point(first + 12);
    look(kart, Math.atan2(ahead[1] - y, ahead[0] - x) - yaw);
  }

  change(now) { this.lane = 1 - this.lane; this.changed = now; }
}

function look(kart, angle) {
  const yaw = clamp(.8 * Math.atan2(Math.sin(angle), Math.cos(angle)), -.6, .6);
  kart.head = [0, 0, yaw, 0];
}

// The person: `go` and `turn` from the keys or the joystick, both -1 to 1.
export class HandDriver {
  constructor() { this.feet = new Feet(); this.turn = 0; }

  drive(kart, go, turn) {
    this.turn += clamp(turn - this.turn, -DT / .12, DT / .12);
    look(kart, .8 * this.turn);
    if (go <= 0) {             // feet off: the motors brake
      this.feet.windup = 0;
      if (!turn) { kart.wanted = [0, 0]; return; }
      go = .35;                // enough to turn round on the spot
    }
    this.feet.push(kart, TOP * go, PLAYER_TURN * this.turn);
  }
}

export class Race {
  // The person drives kart 0, the duck drives itself in kart 1.
  constructor(world, pace = 1) {
    this.world = world;
    this.pace = pace;
    const home = new Track(world.race.track), laneGap = world.race.laneGap;
    this.track = home;
    this.laneGap = laneGap;
    this.lanes = [new Lane(home), new Lane(home.beside(laneGap))];
    // The start line goes at the end of the straightest stretch.
    const { bend, count } = this.lanes[0], sum = (i) => bend.slice(i, i + 20).reduce((a, b) => a + b, 0);
    let best = 0;
    for (let i = 0; i < count - 20; i++) if (sum(i) < sum(best)) best = i;
    this.line = (best + 8) * home.length / count;
    this.reset();
  }

  reset() {
    this.time = 0;
    this.hand = new HandDriver();
    this.driver = new SelfDriver(this.lanes, this.pace, 0);
    const spot = (behind, lane) => {
      const { track } = this.lanes[lane], [x, y] = this.track.at(this.line - behind);
      return track.at(track.locate([x, y])[0]);
    };
    this.world.start([spot(GRID, 1), spot(GRID, 0)]);
    this.runners = this.world.karts.map((kart) => {
      const [along, left] = this.track.locate(kart.pose);
      return { kart, along, left, travelled: -GRID, laps: [], finished: null, stuck: 0 };
    });
  }

  // Runs one control step. Before `started`, the karts wait on the grid.
  step(go, turn, started) {
    const [me, rival] = this.runners;
    if (started) {
      this.time += DT;
      this.hand.drive(me.kart, go, turn);
      this.driver.drive(rival.kart, this.time, { gap: this.gap(rival, me), beside: -me.left, laneGap: this.laneGap,
        speed: me.kart.speed });
    }
    this.world.step();
    for (const runner of this.runners) this.follow(runner);
  }

  // How far `other` is ahead of `runner` on the floor, whatever the lap.
  gap(runner, other) {
    const { length } = this.track, gap = (other.along - runner.along) % length;
    return gap > length / 2 ? gap - length : gap < -length / 2 ? gap + length : gap;
  }

  follow(runner) {
    const { length } = this.track, [along, left] = this.track.locate(runner.kart.pose);
    let move = along - runner.along;
    move -= length * Math.round(move / length);
    const off = left > .32 || left < -this.laneGap - .32;
    // Nothing off the road counts, so cutting across the middle doesn't pay.
    if (!off && Math.abs(move) < .6) {
      runner.travelled += move;
      runner.along = along;
    }
    runner.left = left;
    const waiting = runner.kart.wanted[0] + runner.kart.wanted[1] > .8 && Math.abs(runner.kart.speed) < .02
      && Math.abs(runner.kart.yawRate) < .1;
    runner.stuck = off || waiting || !runner.kart.upright ? runner.stuck + DT : 0;
    if (runner.stuck > 1.5) this.rescue(runner);
    if (runner.finished || runner.travelled < length * (runner.laps.length + 1)) return;
    runner.laps.push(this.time - runner.laps.reduce((sum, value) => sum + value, 0));
    if (runner.laps.length === LAPS) runner.finished = this.time;
  }

  // Lifts a kart back onto the road where it left it, in the lane that is free.
  rescue(runner) {
    const other = this.runners.find((item) => item !== runner);
    const busy = Math.abs(this.gap(runner, other)) < .5 && other.left > -this.laneGap / 2 ? 1 : 0;
    const [x, y] = this.track.at(runner.along), { track } = this.lanes[busy];
    runner.kart.place(...track.at(track.locate([x, y])[0]));
    if (runner === this.runners[1]) Object.assign(this.driver, { lane: busy, changed: this.time });
    runner.stuck = 0;
    this.world.mujoco.mj_forward(this.world.model, this.world.data);
  }

  get touching() {
    const [a, b] = this.runners.map(({ kart }) => kart.pose), dx = a[0] - b[0], dy = a[1] - b[1];
    const c = Math.cos(b[2]), s = Math.sin(b[2]);
    return Math.abs(c * dx + s * dy) < .27 && Math.abs(c * dy - s * dx) < .195;
  }

  // Whether the person is in front.
  get leading() { return this.runners[0].travelled > this.runners[1].travelled; }
}
