// Compare the swing, bicycle, skateboard and skates in the browser code with the Python simulation.
//   uv run python demo/tests/reference_skills.py skills.json && node demo/tests/compare-skills.mjs skills.json
import { readFile } from 'node:fs/promises';
import { Bicycle } from '../src/bicycle.js';
import { Rink } from '../src/skating.js';
import { Skateboard } from '../src/skateboard.js';
import { Swing } from '../src/swing.js';
import { loadSkill } from './load.mjs';

const frames = JSON.parse(await readFile(process.argv[2]));
const trunk = (world) => [world.duck.position];
const rides = {
  swing: [Swing, trunk, (world, step) => world.step(step >= 1000)],
  bicycle: [Bicycle, trunk, (world, step) => world.step(.5, [0, .3, -.3][Math.floor(step / 200) % 3])],
  skateboard: [Skateboard, trunk, (world, step) => {
    if (!step) world.reset(Math.PI / 180);
    world.step(.4 * Math.sin(2 * Math.PI * step * .02 / 6));
  }],
  skating: [Rink, (world) => world.riders.map((rider) => rider.position), (world, step) => {
    if (!step) world.skaters.forEach((skater, i) => skater.reset(i));
    world.step([0, .6, -.6].map((turn) => [1, step > 150 ? turn : 0]));
  }],
};
for (const [name, [Type, places, act]] of Object.entries(rides)) {
  const world = await loadSkill(Type, name), far = [], start = performance.now();
  frames[name].forEach((frame, step) => {
    act(world, step);
    far.push(Math.max(...places(world).map((place, i) => {
      const at = name === 'skating' ? world.riders[i].root : 0;
      return Math.hypot(...place.map((value, axis) => value - frame[at + axis]));
    })));
  });
  const ms = (performance.now() - start) / far.length, cm = (value) => (100 * value).toFixed(2);
  console.log(`${name}: ${cm(far[49])} cm apart after 1 s, ${cm(far[249])} after 5 s, at most ${cm(Math.max(...far))} in`
    + ` ${far.length / 50} s; ends at ${trunk({ duck: world.riders[0] })[0].map((v) => v.toFixed(2))}, upright`
    + ` ${world.riders.map((rider) => rider.upright.toFixed(2))}; ${ms.toFixed(1)} ms for each step`);
}
