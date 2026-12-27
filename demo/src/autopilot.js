// Plays soccer: ball and goal positions in, walking command and head direction out.
// Follows src/mjlab_microduck/wonderduck/soccer/planner.py with exact positions,
// so there is nothing to search for.

const DEG = Math.PI / 180;
const LIMITS = [.3, .2, 1];
const wrap = (angle) => Math.atan2(Math.sin(angle), Math.cos(angle));
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const rotate = ([x, y], angle) =>
  [Math.cos(angle) * x - Math.sin(angle) * y, Math.sin(angle) * x + Math.cos(angle) * y];
export const toRobot = ([x, y], pose) => rotate([x - pose[0], y - pose[1]], -pose[2]);

// Head pitch and yaw that look at the ball.
export function gaze(ball) {
  const reach = Math.max(Math.hypot(...ball) - .06, .02);
  return [clamp(Math.atan2(.205, reach) + .05, 0, .95), clamp(Math.atan2(ball[1], ball[0]), -1, 1)];
}

export class Autopilot {
  constructor() { this.dribbling = false; this.side = 1; }

  // Ball and aim point in the duck's frame: x forward, y left, metres.
  command(ball, goal) {
    const heading = Math.atan2(goal[1] - ball[1], goal[0] - ball[0]);
    const shot = [Math.cos(heading), Math.sin(heading)];
    const behind = ball[0] * shot[0] + ball[1] * shot[1], lateral = shot[0] * ball[1] - shot[1] * ball[0];
    if (this.dribbling) {
      this.dribbling = Math.abs(lateral) <= .065 && Math.abs(heading) <= 35 * DEG && behind >= 0 && behind <= .45;
    } else {
      this.side = lateral >= 0 ? 1 : -1;
      this.dribbling = Math.abs(lateral) < .025 && Math.abs(heading) < 12 * DEG && behind > 0 && behind < .24;
    }
    if (this.dribbling) return this.limit(.25, 4 * lateral, 2.5 * heading);
    const point = this.approach(ball, shot);
    const facing = Math.hypot(...point) > .55 ? Math.atan2(point[1], point[0]) : heading;
    return this.limit(Math.min(2.5 * point[0], LIMITS[0]), 2.5 * point[1], 2.5 * wrap(facing));
  }

  // Next point on the way to the spot behind the ball, walking around the ball.
  approach(ball, shot) {
    const away = [-ball[0], -ball[1]], back = [-shot[0], -shot[1]];
    const around = wrap(Math.atan2(away[1], away[0]) - Math.atan2(back[1], back[0]));
    if (Math.abs(around) < 25 * DEG) return [ball[0] + back[0] * .17, ball[1] + back[1] * .17];
    const distance = Math.max(Math.hypot(...away), 1e-6);
    if (distance < .26 * .8) return away.map((value, i) => value / distance * .26 + ball[i]);
    const remaining = Math.sign(around) * Math.max(Math.abs(around) - 50 * DEG, 0);
    return rotate(back, remaining).map((value, i) => ball[i] + value * .26);
  }

  limit(forward, left, turn) {
    const scale = Math.max(Math.abs(forward) / LIMITS[0], Math.abs(left) / LIMITS[1], 1);
    return [forward / scale, left / scale, clamp(turn, -LIMITS[2], LIMITS[2])];
  }
}
