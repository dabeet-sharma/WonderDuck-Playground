import { readFile } from 'node:fs/promises';
import loadMujoco from '@mujoco/mujoco';
import { Duck } from '../src/duck.js';
import { KartWorld } from '../src/kart.js';

const asset = (name) => readFile(new URL(`../assets/${name}`, import.meta.url));

export async function loadDuck(random) {
  const networks = await asset('networks.bin');
  return new Duck(await loadMujoco(), await asset('scene.xml').then(String), JSON.parse(await asset('robot.json')),
    networks.buffer.slice(networks.byteOffset, networks.byteOffset + networks.byteLength), random);
}

export async function loadKarts() {
  return new KartWorld(await loadMujoco(), await asset('race.xml').then(String), JSON.parse(await asset('race.json')),
    JSON.parse(await asset('robot.json')));
}

export async function loadSkill(Type, name) {
  return new Type(await loadMujoco(), await asset(`${name}.xml`).then(String), JSON.parse(await asset(`${name}.json`)),
    JSON.parse(await asset('robot.json')));
}
