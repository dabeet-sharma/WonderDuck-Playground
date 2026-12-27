// Compare the browser's karts with the Python simulation, step by step.
//   uv run python demo/tests/reference_kart.py kart-reference.json && node demo/tests/compare-kart.mjs kart-reference.json
import { readFile } from 'node:fs/promises';
import { loadKarts } from './load.mjs';

const { plan, frames } = JSON.parse(await readFile(process.argv[2]));
const world = await loadKarts(), [one, two] = world.karts;
world.start([[0, .15, 0], [.1, -.15, 0]]);
const start = performance.now();
let worst = 0;
frames.forEach((frame, step) => {
  if (plan[step]) {
    const [a, b, c, d] = plan[step];
    [one.wanted, two.wanted, one.head] = [[a, b], [c, d], [0, .1, .3 * a, 0]];
  }
  world.step();
  const far = Math.max(...world.karts.map(({ root }) =>
    Math.hypot(frame[root] - world.data.qpos[root], frame[root + 1] - world.data.qpos[root + 1])));
  worst = Math.max(worst, far);
  if (step % 50 === 49) console.log(`step ${step + 1}: karts at most ${(1000 * far).toFixed(3)} mm apart`);
});
console.log(`largest distance ${(1000 * worst).toFixed(2)} mm; ${((performance.now() - start) / frames.length).toFixed(2)} ms for each 20 ms control step`);
console.log('ended at', ...world.karts.map((kart) => kart.pose.map((value) => value.toFixed(3)).join(' ')));
