// Try the trained moves on the browser's duck, each from many starting positions.
//   node demo/tests/moves.mjs flip 40
import { readFile } from 'node:fs/promises';
import { loadDuck } from './load.mjs';

const [move, trials] = [process.argv[2] ?? 'flip', Number(process.argv[3] ?? 40)];
const duck = await loadDuck(() => .5), { data } = duck;
const file = await readFile(new URL('../assets/moves.bin', import.meta.url));
duck.learn(duck.robot.moves, file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
duck.pitch = move !== 'run';
let good = 0, alarms = 0, far = [];
for (let trial = 0; trial < trials; trial++) {
  duck.reset(0, 0, trial * 2.4);
  duck.placeBall(3, 3);
  for (let i = 0; i < 25 + trial % 25; i++) duck.step();
  if (move === 'run') {
    let fell = false;
    for (let i = 0; i < 400; i++) {
      duck.setVelocity(i < 300 ? 1.6 : 0, 0, i > 100 && i < 300 ? (trial % 3 - 1) * .8 : 0, true);
      if (i === 50) duck.start = [...data.qpos.subarray(0, 2)];
      if (i === 100) far.push(Math.hypot(data.qpos[0] - duck.start[0], data.qpos[1] - duck.start[1]));
      duck.step();
      fell ||= duck.fallen;
      alarms += duck.mood !== 'calm';
    }
    good += !fell;
  } else {
    const t = 9 * duck.trunk;
    let turned = 0, before = 0;
    duck.perform(move);
    for (let i = 0; i < 175; i++) {
      duck.step();
      const m = data.xmat, tilt = Math.atan2(move === 'flip' ? -m[t + 6] : m[t + 7], m[t + 8]), step = tilt - before;
      turned += step - 2 * Math.PI * Math.round(step / (2 * Math.PI));
      before = tilt;
      alarms += duck.mood !== 'calm';
    }
    good += Math.abs(turned - 2 * Math.PI) < .3 && duck.upright > .95;
    far.push(Math.hypot(data.qpos[0], data.qpos[1]));
  }
}
far.sort((a, b) => a - b);
console.log(`${move}: ${good} of ${trials} good, ${alarms} steps with a false alarm, median distance ${far[trials >> 1].toFixed(2)} m`);
