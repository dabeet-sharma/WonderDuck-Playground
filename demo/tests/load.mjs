import { readFile } from 'node:fs/promises';
import loadMujoco from '@mujoco/mujoco';
import { Duck } from '../src/duck.js';
import { Network } from '../src/network.js';
import { KartWorld } from '../src/kart.js';

const asset = (name) => readFile(new URL(`../assets/${name}`, import.meta.url));

// The networks with these names, as the Duck wants them.
export async function loadNetworks(...names) {
  const networks = {};
  for (const name of names) {
    const file = await asset(`networks/${name}.bin`);
    networks[name] = new Network(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
  }
  return networks;
}

// The duck in the garden, or in the scene of a skill, knowing `names` besides standing and walking.
export async function loadDuck(random, names = [], scene = 'scene') {
  return new Duck(await loadMujoco(), await asset(`${scene}.xml`).then(String), JSON.parse(await asset('robot.json')),
    await loadNetworks('stand', 'walk', ...names), random);
}

export async function loadKarts() {
  return new KartWorld(await loadMujoco(), await asset('race.xml').then(String), JSON.parse(await asset('race.json')),
    JSON.parse(await asset('robot.json')));
}

export async function loadSkill(Type, name) {
  return new Type(await loadMujoco(), await asset(`${name}.xml`).then(String), JSON.parse(await asset(`${name}.json`)),
    JSON.parse(await asset('robot.json')));
}
