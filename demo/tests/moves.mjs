// Try the trained moves on the browser's duck, each from many starting positions.
//   node demo/tests/moves.mjs flip 40
// Moves: flip, cartwheel, cartwheel-left, breakdance, pirouette, headstand, run, moonwalk.
import { loadDuck } from './load.mjs';

const [move, trials] = [process.argv[2] ?? 'flip', Number(process.argv[3] ?? 40)];
const nets = move === 'headstand' ? ['headstand', 'headstand-down'] : [move];
const duck = await loadDuck(() => .5, nets), { data } = duck;
const gait = move === 'run' || move === 'moonwalk', TAU = 2 * Math.PI;
duck.pitch = !gait;
duck.grip = move === 'pirouette';
// How far the trunk has turned about one of its own axes: 0 forward over the head, 1 sideways, 2 on the spot.
const tilt = (axis) => {
  const m = data.xmat, t = 9 * duck.trunk;
  return axis === 2 ? Math.atan2(m[t + 3], m[t]) : Math.atan2(axis ? m[t + 7] : -m[t + 6], m[t + 8]);
};
const standing = () => duck.upright > .95 && duck.height > .09 && Math.hypot(...data.qvel.subarray(0, 6)) < .5;
let good = 0, alarms = 0, far = [], amount = [];
for (let trial = 0; trial < trials; trial++) {
  duck.reset(0, 0, trial * 2.4);
  duck.placeBall(3, 3);
  for (let i = 0; i < 50 + trial % 25; i++) duck.step();
  const start = [...data.qpos.subarray(0, 2)], away = () => Math.hypot(data.qpos[0] - start[0], data.qpos[1] - start[1]);
  if (gait) {
    let fell = false, speed = 0;
    for (let i = 0; i < 500; i++) {
      const go = i < 300, turn = i > 100 && go ? (trial % 3 - 1) : 0;
      if (move === 'run') duck.setVelocity(go ? 1.6 : 0, 0, .8 * turn, 'run');
      else duck.setVelocity(go ? -.13 : 0, 0, .5 * turn, 'moonwalk');
      if (i === 100) speed = away() / 2;
      duck.step();
      fell ||= duck.fallen;
      alarms += duck.mood !== 'calm';
    }
    good += !fell && standing();
    far.push(speed);
  } else if (move === 'headstand') {
    duck.perform(move);
    let held = true;
    for (let i = 0; i < 250; i++) {
      duck.step();
      if (i >= 100) held &&= duck.upright < -Math.cos(Math.PI / 6);
    }
    duck.finish();
    for (let i = 0; i < 250; i++) duck.step();
    good += held && standing();
    amount.push(held);
    far.push(away());
  } else {
    const axis = { flip: 0, breakdance: 2, pirouette: 2 }[move] ?? 1;
    let turned = 0, before = tilt(axis);
    duck.perform(move);
    for (let i = 0; i < (move === 'breakdance' ? 400 : 200); i++) {
      duck.step();
      const now = tilt(axis), step = now - before;
      // On its back the heading means nothing, so a windmill is counted from the spin about the vertical.
      const m = data.xmat, t = 9 * duck.trunk, w = data.qvel;
      if (move === 'breakdance') turned += .02 * (m[t + 6] * w[3] + m[t + 7] * w[4] + m[t + 8] * w[5]) * (duck.label === move);
      else turned += step - TAU * Math.round(step / TAU);
      before = now;
      alarms += duck.mood !== 'calm';
    }
    amount.push(Math.abs(turned) / TAU);
    good += standing() && (move === 'breakdance' ? Math.abs(turned) > TAU : Math.abs(Math.abs(turned) - TAU) < .5);
    far.push(away());
  }
}
far.sort((a, b) => a - b);
amount.sort((a, b) => a - b);
const middle = (list) => list[list.length >> 1];
console.log(`${move}: ${good} of ${trials} good, ${alarms} steps with a false alarm, median ${gait ? 'speed' : 'distance'} `
  + `${middle(far).toFixed(2)} ${gait ? 'm/s' : 'm'}${amount.length ? `, median turns ${Number(middle(amount)).toFixed(2)}` : ''}`);
