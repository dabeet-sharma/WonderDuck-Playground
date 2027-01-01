// Try the skills that have a scene of their own in the browser's physics.
//   node demo/tests/stunts.mjs [jump-rope limbo long-jump pogo-stick basketball balance-beam stairs] [trials]
import { readFile } from 'node:fs/promises';
import loadMujoco from '@mujoco/mujoco';
import { Basketball, JumpRope, Limbo, LongJump, Pogo, Stairs, Beam } from '../src/stunts.js';
import { loadNetworks } from './load.mjs';

const asset = (name) => readFile(new URL(`../assets/${name}`, import.meta.url)).then(String);
const names = process.argv.slice(2).filter((word) => !Number(word));
const trials = Number(process.argv.slice(2).find(Number) ?? 10);
const mujoco = await loadMujoco(), robot = JSON.parse(await asset('robot.json'));
const make = async (Type, name, ...nets) => new Type(mujoco, await asset(`${name}.xml`), JSON.parse(await asset(`${name}.json`)),
  robot, await loadNetworks('stand', 'walk', ...nets));
// A slightly different start each time: a small turn and a nudge.
const nudge = ({ duck, data }, trial) => {
  const yaw = .03 * ((trial * 7) % 5 - 2);
  data.qpos.set([Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)], duck.q + 3);
  data.qvel[duck.v + 1] = .02 * (trial % 3 - 1);
};

const TESTS = {
  async 'jump-rope'() {
    const game = await make(JumpRope, 'jump-rope', 'jump-rope');
    let good = 0, skips = 0;
    for (let trial = 0; trial < trials; trial++) {
      game.reset();
      nudge(game, trial);
      for (let i = 0; i < 50 + trial; i++) game.step();
      game.start(10, 1.45 + .01 * trial);
      for (let i = 0; i < 600; i++) game.step();
      good += game.skips === 10 && !game.touched && game.standing;
      skips += game.skips;
    }
    return `${good} of ${trials} skipped ten times and stood at the end, ${(skips / trials).toFixed(1)} skips on average`;
  },
  async limbo() {
    const game = await make(Limbo, 'limbo', 'limbo'), report = [];
    for (const height of game.settings.heights) {
      let good = 0;
      for (let trial = 0; trial < trials; trial++) {
        game.reset(height);
        nudge(game, trial);
        for (let i = 0; i < 800 && !game.done; i++) game.step();
        good += game.passed;
      }
      report.push(`${good} of ${trials} under ${+(100 * height).toFixed(1)} cm`);
    }
    return report.join(', ');
  },
  async 'long-jump'() {
    const game = await make(LongJump, 'long-jump', 'run', 'long-jump'), report = [];
    for (const width of [.10, .14, .18]) {
      let good = 0;
      for (let trial = 0; trial < trials; trial++) {
        game.reset(width);
        nudge(game, trial);
        game.data.qpos[game.duck.q] = .04 * (trial % 10) - .2;
        for (let i = 0; i < 50; i++) game.step();
        game.go();
        for (let i = 0; i < 500 && !game.done; i++) game.step();
        good += game.cleared;
      }
      report.push(`${good} of ${trials} over ${Math.round(100 * width)} cm`);
    }
    return report.join(', ');
  },
  async 'pogo-stick'() {
    const game = await make(Pogo, 'pogo-stick', 'pogo', 'pogo-still');
    let good = 0, hops = 0, top = 0;
    for (let trial = 0; trial < trials; trial++) {
      game.reset();
      nudge(game, trial);
      for (let i = 0; i < 100 + trial; i++) game.step();
      game.bounce = true;
      for (let i = 0; i < 500; i++) { game.step(); top = Math.max(top, game.top); }
      game.bounce = false;
      for (let i = 0; i < 400; i++) game.step();
      good += !game.fell && !game.bouncing && game.duck.upright > .97;
      hops += game.hops;
    }
    return `${good} of ${trials} bounced for 10 s, stopped and stood still on the stick; ${(hops / trials).toFixed(0)} hops each, up to ${(100 * top).toFixed(1)} cm`;
  },
  async basketball() {
    const game = await make(Basketball, 'basketball', 'basketball-steer', 'basketball-down');
    let stayed = 0, off = 0, path = 0;
    for (let trial = 0; trial < trials; trial++) {
      game.reset();
      nudge(game, trial);
      for (let i = 0; i < 1000; i++) game.step(i > 100 ? .15 : 0, 0, i > 500 ? .5 * (trial % 2 ? 1 : -1) : 0);
      stayed += game.state === 'on';
      path += game.path;
      game.getOff();
      for (let i = 0; i < 300; i++) game.step();
      off += game.state === 'off' && game.standing && game.duck.height < .2;
    }
    return `${stayed} of ${trials} stayed on for 20 s while steering, ${off} stepped down and stood; the ball rolled ${(path / trials).toFixed(2)} m on average`;
  },
  async 'balance-beam'() {
    const game = await make(Beam, 'balance-beam', 'balance-beam');
    let good = 0, arrived = 0;
    for (let trial = 0; trial < trials; trial++) {
      game.reset();
      nudge(game, trial);
      for (let i = 0; i < 50; i++) game.step(false);
      for (let i = 0; i < 1500 && !game.arrived && !game.fell; i++) game.step();
      for (let i = 0; i < 150; i++) game.step();
      arrived += game.arrived;
      good += game.done;
    }
    return `${good} of ${trials} walked ${game.settings.finish} m along a beam ${1000 * game.settings.width} mm wide, stopped and stood still (${arrived} arrived)`;
  },
  async stairs() {
    const game = await make(Stairs, 'stairs', 'stairs');
    let good = 0, treads = 0;
    for (let trial = 0; trial < trials; trial++) {
      game.reset();
      nudge(game, trial);
      for (let i = 0; i < 1200 && !game.top && !game.fell && !game.out; i++) {
        const [, y, yaw] = game.duck.pose;
        game.step(.14 + .02 * (trial % 4), Math.min(.6, Math.max(-.6, 1.5 * (-Math.atan(y / .5) * .5 - yaw))));
      }
      for (let i = 0; i < 100; i++) game.step();
      good += game.top && !game.fell;
      treads += game.highest;
    }
    return `${good} of ${trials} reached the top of ${game.settings.steps} steps of ${1000 * game.settings.rise} mm, ${(treads / trials).toFixed(1)} steps on average`;
  },
};

for (const name of names.length ? names : Object.keys(TESTS)) console.log(`${name}: ${await TESTS[name]()}`);
