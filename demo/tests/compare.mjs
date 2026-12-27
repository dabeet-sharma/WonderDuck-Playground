// Compare the browser's duck with the Python simulation, step by step.
//   uv run python demo/tests/reference.py reference.json && node demo/tests/compare.mjs reference.json
import { readFile } from 'node:fs/promises';
import { loadDuck } from './load.mjs';

const [WALK, STOP, LIFT, RELEASE] = [25, 200, 275, 460];
const frames = JSON.parse(await readFile(process.argv[2]));
const duck = await loadDuck(() => .5);
let policy = 0, mood = 0, worst = 0;
const start = performance.now();
frames.forEach((frame, step) => {
  if (step === WALK) duck.setVelocity(.25, .05, .4);
  if (step === STOP) duck.setVelocity(0, 0, 0);
  if (step === LIFT) duck.hand.grab();
  if (step >= LIFT && step < RELEASE) {
    const share = Math.min(1, (step - LIFT) / 30) * Math.min(1, Math.max(0, (RELEASE - 10 - step) / 50));
    duck.hand.offset = [.03 * share, 0, .15 * share];
    duck.hand.tilt = [.1 * share, -.15 * share, .3 * share];
  }
  if (step === RELEASE) duck.hand.release();
  duck.step();
  const error = Math.max(...frame.qpos.slice(0, 21).map((value, i) => Math.abs(value - duck.data.qpos[i])));
  worst = Math.max(worst, error);
  policy += frame.policy === duck.label;
  mood += frame.mood === duck.mood;
  if (step % 50 === 0 || step === 1) console.log(`step ${step}: ${duck.label}/${frame.policy} ${duck.mood}, largest difference ${error.toExponential(2)}`);
});
const ms = (performance.now() - start) / frames.length;
console.log(`same behaviour ${policy}/${frames.length}, same mood ${mood}/${frames.length}, largest difference ${worst.toFixed(4)}`);
console.log(`${ms.toFixed(2)} ms for each 20 ms control step; ${duck.fallen ? 'fell' : 'upright'}`);
