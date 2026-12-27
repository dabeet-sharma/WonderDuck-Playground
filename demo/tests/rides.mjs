// Ride the bicycle through pushes, the skateboard through gates and a skating race with a simple driver.
//   node demo/tests/rides.mjs
import { Bicycle } from '../src/bicycle.js';
import { Skateboard } from '../src/skateboard.js';
import { Oval, Racer, Rink } from '../src/skating.js';
import { loadSkill } from './load.mjs';

const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const bicycle = await loadSkill(Bicycle, 'bicycle');
for (const shove of [0, .02, .04, .06, .08]) {
  let good = 0;
  for (let trial = 0; trial < 20; trial++) {
    bicycle.reset();
    for (let i = 0, turn = 0, pushed = 0; i < 900 && !bicycle.fallen; i++) {
      if (i % 150 === 60 + trial) { bicycle.push(i % 300 < 150 ? shove : -shove); pushed = 80; }
      const goal = pushed-- > 0 ? 0 : .5 * [0, 1, -1][Math.floor((i + 7 * trial) / 90) % 3];
      turn += clamp(goal - turn, -.02, .02);
      bicycle.step(trial % 4 ? .5 : .4, turn);
    }
    good += !bicycle.fallen;
  }
  console.log(`bicycle, pushes of ${shove} m/s: ${good} of 20 rides stayed upright`);
}

const board = await loadSkill(Skateboard, 'skateboard'), hits = [];
let falls = 0, seconds = 0;
for (let trial = 0; trial < 20; trial++) {
  board.reset(Math.PI / 180);
  const gates = Array.from({ length: 6 }, (_, i) => [1.9 + 1.5 * i, (i % 2 ? 1 : -1) * (.06 + .12 * ((trial * .618 + i * .37) % 1))]);
  let next = 0, score = 0, heading = 0, i = 0;
  for (; i < 1500 && board.riding && board.pose[0] < 10.9; i++) {
    const [x, y] = board.pose, gate = gates[next];
    if (gate && x > gate[0]) { score += Math.abs(y - gate[1]) < .18; next++; }
    const [u, v] = gates[Math.min(next, 5)], want = Math.atan2(v - y, Math.max(u - x, .3)) - board.pose[2];
    const goal = Math.abs(want) < .05 ? 0 : .55 * Math.sign(want);   // on/off keys
    heading += clamp(goal - heading, -.032, .032);
    board.step(heading);
  }
  falls += !board.riding;
  seconds += i / 50;
  hits.push(score);
}
console.log(`skateboard: gates passed ${hits.join(' ')} of 6, ${falls} falls, ${(seconds / 20).toFixed(1)} s down the hill`);

const rink = await loadSkill(Rink, 'skating'), track = new Oval(rink.settings.track);
for (const effort of [.55, .65, .8, 1]) {
  const racers = rink.riders.map(() => new Racer(track, rink.settings.racer));
  rink.start();
  rink.riders.forEach((_, i) => { rink.place(i, track.point(0, .28 * (i - 1))); racers[i].reset(.28 * (i - 1)); });
  const entries = rink.riders.map(() => ({ s: 0, travelled: 0, down: false, offset: 0, speed: 0, finished: 0, widest: 0, falls: 0 }));
  for (let i = 0; i < 4500 && entries.some((entry) => !entry.finished); i++) {
    rink.step(entries.map((entry, j) => {
      const pose = rink.riders[j].pose;
      if (j) { const [push, turn] = racers[j].act(pose, entry.speed, entries.filter((e) => e !== entry)); return [push * effort, turn]; }
      const [x, y] = track.point(entry.s + .35, .1), a = Math.atan2(y - pose[1], x - pose[0]) - pose[2];
      const turn = Math.atan2(Math.sin(a), Math.cos(a));
      return [1, Math.abs(turn) < .12 ? 0 : Math.sign(turn)];           // on/off keys
    }));
    entries.forEach((entry, j) => {
      const [s, offset] = track.locate(rink.riders[j].pose);
      entry.travelled += track.gap(entry.s, s);
      Object.assign(entry, { s, offset, speed: rink.speed(j), widest: Math.max(entry.widest, Math.abs(offset)) });
      if (!entry.finished && entry.travelled > 2 * track.length) entry.finished = i / 50;
      if (rink.fallen(j)) { entry.falls++; rink.place(j, track.point(s, 0)); }
    });
  }
  console.log(`skating, others at ${effort}: ${entries.map((e) =>
    `${e.finished.toFixed(1)} s (widest ${e.widest.toFixed(2)} m, ${e.falls} falls)`).join(', ')}`);
}
