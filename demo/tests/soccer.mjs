// Let the autopilot play from random starts, as in experiments/soccer.
//   node demo/tests/soccer.mjs [attempts] [first seed]
import { Autopilot, gaze, toRobot } from '../src/autopilot.js';
import { loadDuck } from './load.mjs';

const attempts = Number(process.argv[2] ?? 50), first = Number(process.argv[3] ?? 0);
const duck = await loadDuck();
const count = { goal: 0, wide: 0, fall: 0, timeout: 0 }, times = [];
for (let seed = first; seed < first + attempts; seed++) {
  let state = seed + 1;
  const random = () => {  // mulberry32
    state = state + 0x6D2B79F5 | 0;
    let t = Math.imul(state ^ state >>> 15, 1 | state);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 2 ** 32;
  };
  const ball = [.6 * random(), random() - .5], angle = 2 * Math.PI * random(), distance = .35 + .55 * random();
  duck.reset(ball[0] + distance * Math.cos(angle), ball[1] + distance * Math.sin(angle), 2 * Math.PI * random());
  duck.placeBall(...ball);
  const pilot = new Autopilot();
  let outcome = 'timeout', step = 0;
  for (; step < 3000 && outcome === 'timeout'; step++) {
    const pose = duck.pose, seen = toRobot(duck.ballPosition, pose);
    duck.setVelocity(...pilot.command(seen, toRobot([1.58, 0], pose)));
    const [pitch, yaw] = gaze(seen);
    duck.headOffset = [0, pitch, yaw, 0];
    duck.step();
    const [x, y] = duck.ballPosition;
    if (x > 1.535) outcome = Math.abs(y) < .25 ? 'goal' : 'wide';
    else if (duck.fallen) outcome = 'fall';
  }
  count[outcome]++;
  if (outcome === 'goal') times.push(step / 50);
}
times.sort((a, b) => a - b);
console.log(JSON.stringify({ attempts, first, ...count, median_seconds: times[times.length >> 1] }));
