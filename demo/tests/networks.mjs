// Check that the browser's code gives the same answers as onnxruntime for every network.
//   node demo/tests/networks.mjs
import { readdir, readFile } from 'node:fs/promises';
import { Network } from '../src/network.js';

const folder = new URL('../assets/networks/', import.meta.url);
let worst = 0;
for (const name of (await readdir(folder)).sort()) {
  const file = await readFile(new URL(name, folder));
  const network = new Network(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  let error = 0;
  for (const [seen, answer] of network.examples)
    network.act(Float32Array.from(seen)).forEach((value, i) => { error = Math.max(error, Math.abs(value - answer[i])); });
  worst = Math.max(worst, error);
  console.log(`${name}: largest difference ${error.toExponential(1)}`);
}
if (worst > 1e-3) throw new Error('A network gives other answers in the browser');
