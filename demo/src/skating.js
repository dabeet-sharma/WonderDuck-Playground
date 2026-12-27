// Roller skating by a rule, and the racecraft of the ducks that skate by themselves.
// Follows src/mjlab_microduck/wonderduck/skating/ (gait.py, racer.py, track.py, rink.py) with exact positions.

import { CONTROL_DT as DT, SkillWorld } from './world.js';

const TAU = 2 * Math.PI, { sin, cos, abs, max, min, hypot, atan2, acos, sign } = Math;
const clamp = (value, low, high) => min(high, max(low, value));
const wrap = (angle) => atan2(sin(angle), cos(angle));
const THIGH = [-.035782862, -.022004439], THIGH_LENGTH = hypot(...THIGH), SHANK_LENGTH = .042000005;
const HOME_ANKLE = [-.0091, -.0728], HOME_HEAD = [.411106851153, .349747619638, 0, 0];
const TOE_LIMITS = [-.49, .31], SPREAD_LIMITS = [-.6, .31];

export class Oval {
  constructor({ straight, radius, half_width: halfWidth }) {
    Object.assign(this, { straight, radius, halfWidth, length: 2 * straight + TAU * radius });
  }

  // [x, y, direction of travel]. The start line is halfway down the lower straight.
  point(s, offset = 0) {
    const half = this.straight / 2, arc = Math.PI * this.radius, r = this.radius, near = r - offset;
    s = (((s + half) % this.length) + this.length) % this.length;
    if (s < this.straight) return [s - half, -near, 0];
    s -= this.straight;
    if (s < arc) return [half + near * sin(s / r), -near * cos(s / r), s / r];
    s -= arc;
    if (s < this.straight) return [half - s, near, Math.PI];
    const angle = (s - this.straight) / r;
    return [-half - near * sin(angle), near * cos(angle), angle - Math.PI];
  }

  // [metres along, metres to the inside] of the nearest part of the middle line.
  locate([x, y]) {
    const half = this.straight / 2, arc = Math.PI * this.radius, r = this.radius;
    let s, offset;
    if (abs(x) <= half) [s, offset] = y < 0 ? [x, y + r] : [this.straight + arc - x, r - y];
    else if (x > half) [s, offset] = [half + r * (atan2(y, x - half) + Math.PI / 2), r - hypot(x - half, y)];
    else [s, offset] = [this.length - half - r * (Math.PI / 2 - atan2(-y, -half - x)), r - hypot(x + half, y)];
    return [((s % this.length) + this.length) % this.length, offset];
  }

  // How far `other` is ahead, between minus and plus half a lap.
  gap(s, other) {
    const { length } = this, value = (other - s + length / 2) % length;
    return (value < 0 ? value + length : value) - length / 2;
  }

  curve(s) {
    const lap = this.length / 2;
    return ((((s + this.straight / 2) % lap) + lap) % lap) > this.straight ? 1 : 0;
  }
}

// Hip pitch, knee and ankle that put the ankle at a point below the hip.
function legAngles(forward, up, footPitch) {
  const distance = max(min(hypot(forward, up), .999 * (THIGH_LENGTH + SHANK_LENGTH)), .05), line = atan2(-forward, -up);
  const bend = acos((THIGH_LENGTH ** 2 + distance ** 2 - SHANK_LENGTH ** 2) / (2 * THIGH_LENGTH * distance));
  const knee = acos((SHANK_LENGTH ** 2 + distance ** 2 - THIGH_LENGTH ** 2) / (2 * SHANK_LENGTH * distance));
  const hip = line + bend - atan2(-THIGH[0], -THIGH[1]), shank = line - knee;
  return [hip, hip - shank, footPitch - shank];
}

// The swizzle: both skates stay on the floor, and every sideways push also rolls the duck forward.
export class Skater {
  constructor(gait) { this.gait = gait; this.reset(); }

  reset(phase = 0) { this.phase = phase; this.push = this.turn = 0; }

  // `push` runs from 0 (glide) to 1 (full strokes), `turn` from -1 (right) to 1 (left).
  step(gyro, gravity, joints, push, turn) {
    const c = this.gait;
    this.push += clamp(clamp(push, 0, 1) - this.push, -2 * DT, DT);
    this.turn += .15 * (clamp(turn, -1, 1) - this.turn);
    this.phase = (this.phase + TAU * c.frequency * DT) % TAU;
    const s = this.phase, a = this.push, steer = this.turn + c.yaw_d * (this.turn * c.turn_rate - gyro[2]);
    const pitch = atan2(gravity[0], -gravity[2]) - c.lean, roll = atan2(-gravity[1], -gravity[2]);
    const footX = c.foot_p * pitch + c.foot_d * gyro[1], footPitch = c.ankle_p * pitch + c.ankle_d * gyro[1] - c.lean;
    const lean = c.roll_p * roll + c.roll_d * gyro[0] + c.turn_lean * steer, targets = Array(14).fill(0);
    for (const [start, side] of [[0, 1], [9, -1]]) {
      const outer = 1 - side * c.turn_push * steer;
      let spread = c.spread + a * outer * c.spread_size * (1 - cos(s)) / 2 - side * lean
        + side * steer * a * c.turn_rock * sin(s + c.turn_rock_lead);
      let toe = c.toe + a * outer * c.toe_size * sin(s + c.toe_lead) + c.turn_toe * abs(steer) + side * c.turn_yaw * steer;
      const x = HOME_ANKLE[0] + c.forward + footX + a * c.sway * sin(s + c.sway_lead)
        + side * steer * (c.stagger + a * c.stagger_stroke * sin(s));
      const z = HOME_ANKLE[1] - c.height - a * c.bob * sin(s + c.bob_lead)
        - side * steer * a * c.turn_shift * sin(s + c.turn_shift_lead);
      const spreadNow = side * joints[start + 1], toeNow = -side * joints[start];
      toe += c.toe_fix * (spread - spreadNow);
      toe += c.toe_boost * (toe - toeNow);
      spread += c.spread_boost * (spread - spreadNow);
      const [hip, knee, ankle] = legAngles(x, z, footPitch);
      [-side * clamp(toe, ...TOE_LIMITS), side * clamp(spread, ...SPREAD_LIMITS), side * hip, side * knee, side * ankle]
        .forEach((value, i) => { targets[start + i] = value; });
    }
    HOME_HEAD.forEach((value, i) => { targets[5 + i] = value; });
    return targets;
  }
}

// Which line to skate, when to pass and when to wait.
export class Racer {
  constructor(track, cfg) {
    this.track = track;
    this.cfg = cfg;
    const limit = track.halfWidth - cfg.edge_margin;
    this.lanes = Array.from({ length: cfg.lanes }, (_, i) => -limit + 2 * limit * i / (cfg.lanes - 1));
    this.reset();
  }

  reset(offset = 0) { this.wait = 0; this.line = this.goal = offset; }

  // Metres lost on a lane over the next few seconds.
  cost(lane, s, offset, speed, rivals, turning) {
    const c = this.cfg, { track } = this, ahead = max(speed, .15) * c.horizon;
    let cost = -turning * max(ahead, 1) * lane / track.radius;
    cost += c.commit * abs(lane - this.goal) / (this.lanes[1] - this.lanes[0]);
    const ground = speed * (1 - track.curve(s) * offset / track.radius);
    cost += turning * c.corner_worth * max(0, ground - c.corner_rate * (track.radius - lane)) * c.horizon;
    for (const rival of rivals) {
      const gap = track.gap(s, rival.s), room = rival.down ? c.down_room : 1, width = c.width * room, length = c.length * room;
      if (abs(gap) < length) {               // never move into a duck alongside
        const side = rival.offset - offset < 0 ? -1 : 1, space = (rival.offset - lane) * side;
        if (space < width) cost += 3 + width - space;
      } else if (gap > 0 && gap < ahead + length && abs(rival.offset - lane) < width) {
        const closing = speed - rival.speed;
        if (max(gap - length, 0) / max(closing, .02) < c.horizon || gap < c.follow_gap)
          cost += (.5 + .5 * (1 - abs(rival.offset - lane) / width)) * (c.pass_bonus + max(closing, 0) * c.horizon);
      } else if (gap > -c.follow_gap && gap < 0 && abs(rival.offset - lane) < c.width
        && c.width < abs(rival.offset - offset) + .02) cost += .5;
    }
    return cost;
  }

  // [push, turn] for the skater.
  act(pose, speed, rivals) {
    const c = this.cfg, { track } = this, [s, offset] = track.locate(pose);
    this.wait -= DT;
    if (this.wait <= 0) {
      this.wait = c.decide_every;
      const stretch = max(max(speed, .15) * c.horizon, 1);
      const turning = [0, 1, 2, 3, 4, 5].reduce((sum, i) => sum + track.curve(s + stretch * i / 5), 0) / 6;
      const costs = this.lanes.map((lane) => this.cost(lane, s, offset, speed, rivals, turning));
      this.goal = this.lanes[costs.indexOf(min(...costs))];
    }
    this.line += clamp(this.goal - this.line, -c.lane_change * DT, c.lane_change * DT);
    const [x, y] = track.point(s + c.lookahead + c.lookahead_time * max(speed, 0), this.line);
    const turn = c.turn_gain * wrap(atan2(y - pose[1], x - pose[0]) - pose[2]) / c.full_turn;
    const reach = c.brake_time * max(speed, 0);
    let push = c.effort;
    if ([0, 1, 2, 3].some((i) => track.curve(s + reach * i / 3)))
      push = min(push, max(c.corner_push, 5 * (c.corner_rate * track.radius - speed) + 1));
    for (const rival of rivals) {
      const gap = track.gap(s, rival.s) * (1 - track.curve(s) * offset / track.radius);
      if (gap > 0 && gap < c.follow_gap + c.glide_time * max(speed - rival.speed, 0) && abs(rival.offset - offset) < c.width * .8) {
        const wanted = rival.speed + gap - c.length - .05;
        push = min(push, max(c.wait_push * track.curve(s + reach / 2), min(1, 5 * (wanted - speed) + .5)));
      }
    }
    return [push, clamp(turn, -1, 1)];
  }
}

export class Rink extends SkillWorld {
  constructor(mujoco, scene, settings, robot) {
    super(mujoco, scene, settings, robot, Array.from({ length: settings.ducks }, (_, i) => `duck${i}_`));
    this.skaters = this.riders.map(() => new Skater(settings.gait));
  }

  // Puts one duck on its skates, standing still.
  place(index, [x, y, yaw]) {
    const { data, settings } = this, rider = this.riders[index];
    data.qpos.set([x, y, settings.stance, cos(yaw / 2), 0, 0, sin(yaw / 2)], rider.root);
    data.qvel.fill(0, rider.rootSpeed, rider.rootSpeed + 6);
    rider.servos.places.forEach(({ q, dof }, i) => { data.qpos[q] = settings.home[i]; data.qvel[dof] = 0; });
    rider.rest();
    this.skaters[index].reset(index);
  }

  // Forward speed over the floor.
  speed(index) {
    const { qvel } = this.data, { rootSpeed: v, pose } = this.riders[index];
    return qvel[v] * cos(pose[2]) + qvel[v + 1] * sin(pose[2]);
  }

  fallen(index) { return this.riders[index].upright < .6 || this.data.xpos[3 * this.riders[index].trunk + 2] < .07; }

  // One [push, turn] for each duck, or nothing for a duck that has given up.
  step(commands) {
    this.riders.forEach((rider, i) => {
      const { limits } = this.settings;
      rider.targets = (commands[i] ? this.skaters[i].step(rider.gyro, rider.gravity, rider.joints, ...commands[i])
        : this.settings.home).map((value, j) => clamp(value, ...limits[j]));
    });
    super.step();
  }
}
