import { readFile } from 'node:fs/promises';
import loadMujoco from '@mujoco/mujoco';
import { Duck } from '../src/duck.js';

const asset = (name) => readFile(new URL(`../assets/${name}`, import.meta.url));

export async function loadDuck(random) {
  const networks = await asset('networks.bin');
  return new Duck(await loadMujoco(), await asset('scene.xml').then(String), JSON.parse(await asset('robot.json')),
    networks.buffer.slice(networks.byteOffset, networks.byteOffset + networks.byteLength), random);
}
