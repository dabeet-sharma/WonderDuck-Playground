// The race as a game: countdown, laps, bumps and who won.

import { LAPS } from './race.js';

const DT = .02;
const PACES = [.65, .75, .85, .95];    // of the other duck; it gets faster each time it loses
const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export class RaceGame {
  constructor(race, view, sounds, input) {
    Object.assign(this, { race, view, sounds, input });
    this.level = 0;
    this.startOver();
  }

  startOver() {
    if (this.won) this.level = Math.min(this.level + 1, PACES.length - 1);
    this.race.pace = PACES[this.level];
    this.race.reset();
    this.countdown = 3.6;
    this.won = null;
    this.bumped = -10;
    this.quacks = [0, 0];
    this.shouting = 0;
    $('shout').classList.remove('on');
    this.view.settle();
  }

  shout(words, seconds) {
    $('shout').textContent = words;
    $('shout').classList.add('on');
    this.shouting = seconds;
  }

  quack(index) {
    this.sounds.quack();
    this.quacks[index] = .35;
  }

  drive() {
    const { keys, stick } = this.input, held = (...names) => names.some((name) => keys.has(name)) ? 1 : 0;
    return [clamp(held('ArrowUp', 'KeyW') - held('ArrowDown', 'KeyS') + 1.3 * stick[1], -1, 1),
      clamp(held('ArrowLeft', 'KeyA') - held('ArrowRight', 'KeyD') - stick[0], -1, 1)];
  }

  step() {
    const { race } = this, [me, rival] = race.runners;
    if (this.countdown > 0) {
      const count = Math.ceil(this.countdown);
      this.countdown -= DT;
      if (this.countdown <= 0) this.shout('Go!', .8);
      else if (count <= 3 && count !== this.count) this.shout(String(count), 1.1);
      this.count = count;
    }
    race.step(...this.drive(), this.countdown <= 0);
    if (this.input.horn) this.quack(0);
    this.input.horn = false;
    race.world.karts.forEach((kart, i) => {
      kart.mouth = Math.sin(Math.PI * Math.max(this.quacks[i], 0) / .35);
      this.quacks[i] -= DT;
    });
    if (race.touching && race.time - this.bumped > 2.5) {
      this.bumped = race.time;
      this.quack(1);
    }
    if (this.won === null && (me.finished || rival.finished)) {
      this.won = Boolean(me.finished);
      this.quack(this.won ? 0 : 1);
      this.shout(this.won ? 'You win!' : 'Duck wins!', 3);
    }
    if ((this.shouting -= DT) <= 0) $('shout').classList.remove('on');
    this.view.stepped();
  }

  draw(blend, seconds) { this.view.draw(blend, seconds); }

  status() {
    const { race, won } = this, [me, rival] = race.runners;
    if (won) return 'It wants a rematch, and next time it will pedal harder.';
    if (won === false) return `The duck did ${LAPS} laps in ${rival.finished.toFixed(1)} seconds.`;
    if (race.time < 6) return 'Your duck pushes a pedal with each foot, one for each back wheel.';
    if (me.stuck > .4) return 'Off the road. It will be put back.';
    const metres = Math.abs(me.travelled - rival.travelled);
    if (metres < .25) return 'Side by side!';
    return `${race.leading ? 'You are' : 'The duck is'} ${metres.toFixed(1)} m ahead.`;
  }

  hud() {
    const { race } = this, [me] = race.runners, best = me.laps.length ? Math.min(...me.laps) : null;
    $('yours').textContent = Math.min(me.laps.length + 1, LAPS);
    $('clock').textContent = (me.finished ?? race.time).toFixed(1);
    $('best').textContent = best ? `best lap ${best.toFixed(1)}` : 'seconds';
    $('ducks').textContent = race.leading ? '1st' : '2nd';
    const now = performance.now();
    if (!(now - this.told < 400)) {    // slow enough to read
      this.told = now;
      $('status').textContent = this.status();
    }
    $('again').textContent = this.won === null ? 'Start over' : 'Race again';
    race.world.karts[0].wanted.forEach((_, side) =>
      $(side ? 'right-foot' : 'left-foot').style.setProperty('--down', clamp(race.world.karts[0].pressed(side), 0, 1).toFixed(2)));
    this.sounds.hum(race.world.karts[0].speed);
    const bubble = $('bubble'), place = this.view.above(1);
    const words = this.won ? 'Hmph.' : race.time - this.bumped < 1.4 ? 'Watch it!' : '';
    bubble.hidden = !words || !place;
    if (bubble.hidden) return;
    bubble.textContent = words;
    bubble.className = this.won ? 'sulking' : 'mad';
    const half = bubble.offsetWidth / 2;
    bubble.style.transform = `translate(${clamp(place[0] - half, 8, innerWidth - 2 * half - 8)}px, ${Math.max(place[1] - 44, 8)}px)`;
  }
}
