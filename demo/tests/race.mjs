// Race the duck with a simple driver on on/off keys, or with random keys.
//   node demo/tests/race.mjs 0.75          pace of the duck that drives itself, 1 is its fastest
//   node demo/tests/race.mjs 0.75 random   keys pressed at random for a minute
import { Race } from '../src/race.js';
import { loadKarts } from './load.mjs';

const race = new Race(await loadKarts(), Number(process.argv[2] ?? .75)), random = process.argv[3] === 'random';
const [me, rival] = race.runners, limit = random ? 60 : 100;
let seed = 7, go = 1, turn = 0, rescues = [0, 0], touching = 0, tipped = 0, ticks = 0;
const dice = () => (seed = seed * 16807 % 2147483647) / 2147483647;
const rescue = race.rescue.bind(race);
race.rescue = (runner) => { rescues[race.runners.indexOf(runner)]++; if (!runner.kart.upright) tipped++; rescue(runner); };
const start = performance.now();
while (race.time < limit && (random || !me.finished || !rival.finished)) {
  if (random && ticks % 30 === 0) [go, turn] = [dice() < .8 ? 1 : 0, Math.floor(3 * dice()) - 1];
  if (!random && ticks % 6 === 0) {
    const lane = race.lanes[Math.abs(race.gap(me, rival)) < .5 ? 1 : 0];   // room to pass
    const [x, y, yaw] = me.kart.pose, [u, v] = lane.point(lane.index(lane.track.locate([x, y])[0]) + 8);
    const angle = Math.atan2(v - y, u - x) - yaw, error = Math.atan2(Math.sin(angle), Math.cos(angle));
    turn = Math.abs(error) > .18 ? Math.sign(error) : 0;
  }
  race.step(go, turn, true);
  touching += race.touching;
  ticks++;
}
for (const [name, runner] of [['keys', me], ['duck', rival]])
  console.log(name, `${runner.travelled.toFixed(1)} m, laps`, runner.laps.map((lap) => lap.toFixed(1)).join(' '),
    runner.finished ? `finished after ${runner.finished.toFixed(1)} s` : 'not finished');
console.log(`put back on the road: keys ${rescues[0]}, duck ${rescues[1]} (${tipped} tipped over); touching for ${(touching / 50).toFixed(1)} s`);
console.log(`${((performance.now() - start) / ticks).toFixed(1)} ms for each 20 ms step`);
