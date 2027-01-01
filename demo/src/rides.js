// The swing, bicycle, skateboard and roller skating race as games.

import { Bicycle } from './bicycle.js';
import { RideView, cone, ground } from './ride-view.js';
import { Skateboard } from './skateboard.js';
import { Oval, Racer, Rink } from './skating.js';
import { Swing } from './swing.js';
import { CONTROL_DT as DT } from './world.js';

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const wrap = (angle) => Math.atan2(Math.sin(angle), Math.cos(angle));
const degrees = (angle) => `${Math.round(angle * 180 / Math.PI)}°`;

export class Ride {
  constructor({ sounds, input }) { Object.assign(this, { sounds, input, shouting: 0, quacking: 0 }); }

  // Forward and left, from -1 to 1.
  get wish() {
    const { keys, stick } = this.input, held = (...names) => names.some((name) => keys.has(name)) ? 1 : 0;
    return [clamp(held('ArrowUp', 'KeyW') - held('ArrowDown', 'KeyS') + 1.3 * stick[1], -1, 1),
      clamp(held('ArrowLeft', 'KeyA') - held('ArrowRight', 'KeyD') - stick[0], -1, 1)];
  }

  shout(words, seconds = 1.2) {
    $('shout').textContent = words;
    $('shout').classList.add('on');
    this.shouting = seconds;
  }

  quack(rider = 0) {
    this.sounds.quack();
    this.quacking = .35;
    this.quacker = rider;
  }

  startOver() {
    this.shouting = 0;
    $('shout').classList.remove('on');
    this.restart();
    this.view.settle();
  }

  step() {
    this.play();
    if (this.quacking > 0) {
      this.quacking -= DT;
      this.world.riders[this.quacker].mouth = Math.sin(Math.PI * Math.max(this.quacking, 0) / .35);
    }
    if (this.shouting > 0 && (this.shouting -= DT) <= 0) $('shout').classList.remove('on');
    this.view.stepped();
  }

  draw(blend, seconds) { this.view.draw(blend, seconds); }

  hud() {
    const now = performance.now();
    if (now - this.told < 200) return;     // slow enough to read
    this.told = now;
    const status = this.status();
    if ($('status').textContent !== status) $('status').textContent = status;
    ['yours', 'clock', 'ducks'].forEach((id, i) => { $(id).textContent = this.numbers[i]; });
  }
}

export class SwingGame extends Ride {
  labels = ['now', 'highest swing', 'swings'];

  constructor(page, scene, settings, look, lookData) {
    super(page);
    this.world = new Swing(page.mujoco, scene, settings, page.robot);
    this.view = new RideView(page.garden.view, this.world, look, lookData, { ropes: settings.cords,
      camera: () => ({ at: [0, 0, .37], heading: 1.15, far: 1.5, up: .55, free: true }) });
    ground(this.view.scene, 2.4, 1.8, (g) => {
      g.fillStyle = '#ead9a8';
      g.beginPath();
      g.ellipse(0, 0, 1.15, .85, 0, 0, 7);
      g.fill();
    });
  }

  restart() {
    this.world.reset();
    this.time = this.best = this.count = this.size = this.peak = 0;
    this.setBrake(false);
  }

  setBrake(on) {
    this.brake = on;
    $('act').textContent = on ? 'Swing again' : 'Stop swinging';
  }

  act() { this.setBrake(!this.brake); }

  play() {
    const before = this.world.angle;
    this.world.step(this.brake);
    const { angle } = this.world;
    this.time += DT;
    this.peak = Math.max(this.peak, Math.abs(angle));
    if (before < 0 && angle >= 0) {        // once for every swing there and back
      if (this.peak > .1) this.count++;
      if (this.peak > .7 && this.best <= .7) this.quack();
      this.size = this.peak;
      this.best = Math.max(this.best, this.peak);
      this.peak = 0;
    }
  }

  get numbers() { return [degrees(Math.abs(this.world.angle)), degrees(this.best), this.count]; }

  status() {
    if (this.brake) return this.size > .15 ? 'It moves against the swing to slow down.' : 'It is sitting still.';
    if (this.size > .7) return 'High enough. Now it only keeps going.';
    return this.time < 4 ? 'Nobody pushes. It starts by kicking its legs.' : 'It leans and kicks in time, and goes a little higher each swing.';
  }
}

export class BicycleGame extends Ride {
  labels = ['km/h', 'pushes survived', 'best'];

  constructor(page, scene, settings, look, lookData) {
    super(page);
    this.world = new Bicycle(page.mujoco, scene, settings, page.robot);
    const place = () => {
      const [x, y, yaw] = this.world.duck.pose;
      return { at: [x + .1 * Math.cos(yaw), y + .1 * Math.sin(yaw), .11], heading: yaw + .45, far: .66, up: .36 };
    };
    this.view = new RideView(page.garden.view, this.world, look, lookData, { camera: place,
      bushes: (i) => { const far = 7.4 + 2 * ((i * .618) % 1), angle = 2.399963 * i; return [far * Math.cos(angle), far * Math.sin(angle)]; } });
    const wide = 6.6;
    ground(this.view.scene, 13.4, 13.4, (g) => {
      const disc = (radius, colour) => { g.fillStyle = colour; g.beginPath(); g.arc(0, 0, radius, 0, 7); g.fill(); };
      disc(wide + .06, '#fffdf4');
      disc(wide, '#5b6470');
      g.strokeStyle = '#6a7480';
      g.lineWidth = .012;
      for (let i = .5 - wide; i < wide; i += .5) {
        const reach = Math.sqrt(wide ** 2 - i * i);
        g.beginPath();
        g.moveTo(i, -reach); g.lineTo(i, reach);
        g.moveTo(-reach, i); g.lineTo(reach, i);
        g.stroke();
      }
      g.strokeStyle = '#ffd100';
      g.lineWidth = .03;
      for (const side of [-1, 1]) { g.beginPath(); g.arc(side * 1.2, 0, 1.2, 0, 7); g.stroke(); }
    }, { scale: 150 });
    this.best = 0;
  }

  restart() {
    this.world.reset();
    this.time = this.turn = this.down = this.pushed = this.pushes = this.survived = 0;
  }

  // A sideways shove, from either side in turn and a little harder each time.
  act() {
    if (this.down || this.pushed > 0) return;
    this.world.push((this.pushes % 2 ? 1 : -1) * (.02 + .007 * this.pushes));
    this.pushes++;
    this.pushed = 1.6;
  }

  play() {
    const { world } = this, [forward, left] = this.wish, [x, y, yaw] = world.duck.pose;
    let turn = this.pushed > 0 ? 0 : .5 * left;      // after a push it only minds its balance
    // Near the edge the duck turns back by itself.
    const inward = wrap(Math.atan2(-y, -x) - yaw);
    this.returning = Math.hypot(x, y) > 2.5 && Math.abs(inward) > .4;
    if (this.returning && !(this.pushed > 0)) turn = .5 * Math.sign(inward);
    this.turn += clamp(turn - this.turn, -DT, DT);
    world.step(forward < -.2 ? .4 : .5, this.turn);
    this.time += DT;
    if (this.pushed > 0 && (this.pushed -= DT) <= 0 && !this.down) this.best = Math.max(this.best, ++this.survived);
    if (world.fallen && !this.down) {
      this.quack();
      this.shout('Oops!');
      this.down = DT;
    }
    if (this.down && (this.down += DT) > 2.4) this.startOver();
  }

  get numbers() { return [(3.6 * Math.max(0, this.world.pace)).toFixed(1), this.survived, this.best]; }

  status() {
    if (this.down) return 'It fell over. It will try again.';
    if (this.pushed > 0) return 'It steers into the fall to catch itself. The next push is harder.';
    if (this.returning) return 'That is the edge. It turns back by itself.';
    return 'No side wheels: it pedals with its feet and keeps its balance by steering with its head.';
  }
}

// Four gates on a slope of 1.5 degrees: with its weight in the right places the board stays under the duck for about 10 s.
const GATES = 4, FIRST_GATE = 1.5, GATE_GAP = 1, GATE_HALF = .18, ROAD = .75, SLOPE = 1.5 * Math.PI / 180;

export class SkateboardGame extends Ride {
  labels = ['gates', 'seconds', 'best'];

  constructor(page, scene, settings, look, lookData) {
    super(page);
    this.world = new Skateboard(page.mujoco, scene, settings, page.robot);
    this.finish = FIRST_GATE + GATE_GAP * GATES;
    const middle = this.finish / 2, half = middle + 1.6;
    this.view = new RideView(page.garden.view, this.world, look, lookData, {
      camera: () => { const [x, y] = this.world.pose; return { at: [x + .16, y, .13], heading: 0, far: .78, up: .42 }; },
      bushes: (i) => [middle + (2 * ((i * .618) % 1) - 1) * (half + 4), (i % 2 ? 1 : -1) * (1.5 + 3 * ((i * .414) % 1))] });
    const { scene: garden } = this.view;
    ground(garden, 2 * half, 2 * ROAD + .1, (g) => {
      g.fillStyle = '#fffdf4';
      g.fillRect(middle - half, -ROAD - .04, 2 * half, 2 * ROAD + .08);
      g.fillStyle = '#5b6470';
      g.fillRect(middle - half, -ROAD, 2 * half, 2 * ROAD);
      g.fillStyle = '#ffd100';
      for (let x = middle - half; x < middle + half; x += .5) g.fillRect(x, -.01, .25, .02);
      for (let row = 0; row < 2; row++) for (let i = 0; i < 15; i++) {
        g.fillStyle = (row + i) % 2 ? '#24272c' : '#fffdf4';
        g.fillRect(this.finish + .1 * row, -ROAD + .1 * i, .1, .1);
      }
    }, { x: middle });
    this.gates = Array.from({ length: GATES }, (_, i) => ({ x: FIRST_GATE + GATE_GAP * i,
      cones: [0, 1].map(() => cone(garden, 0, 0)) }));
    this.best = null;
  }

  restart() {
    this.world.reset(SLOPE);
    this.gates.forEach((gate, i) => {
      gate.y = (i % 2 ? 1 : -1) * (.06 + .12 * Math.random());
      gate.passed = null;
      gate.cones.forEach((mesh, side) => {
        mesh.position.set(gate.x, gate.y + (side ? 1 : -1) * GATE_HALF, 0);
        mesh.material.color.set(0xff7a1a);
      });
    });
    this.time = this.heading = this.over = this.next = this.score = 0;
  }

  play() {
    const { world } = this, [, left] = this.wish;
    const goal = clamp(.55 * left, -.55, .55);
    this.heading += clamp(goal - this.heading, -1.6 * DT, 1.6 * DT);
    const [x, y] = world.pose, gate = this.gates[this.next];
    world.step(this.heading);
    if (gate && x > gate.x) {
      gate.passed = Math.abs(y - gate.y) < GATE_HALF;
      gate.cones.forEach((mesh) => mesh.material.color.set(gate.passed ? 0xffd100 : 0xc9ccd0));
      this.score += gate.passed;
      this.next++;
    }
    if (this.over) {
      if ((this.over += DT) > (world.riding ? 1.8 : 3.2)) this.startOver();
      return;
    }
    this.time += DT;
    if (!world.riding || Math.abs(y) > ROAD + .1) {
      this.over = DT;
      this.quack();
      this.shout(world.riding ? 'Off the road!' : 'Oops!');
    } else if (x > this.finish) {
      this.over = DT;
      this.best = Math.max(this.best ?? 0, this.score);
      this.quack();
      this.shout(this.score === GATES ? 'Perfect!' : `${this.score} of ${GATES}`, 2);
    }
  }

  get numbers() { return [this.score, this.time.toFixed(1), this.best ?? '–']; }

  status() {
    if (this.over) return 'Back to the top of the hill.';
    if (this.time < 4) return 'A gentle slope keeps it rolling. It can’t push off by itself yet.';
    return 'It steers by leaning, as people do, so turn early.';
  }
}

const LAPS = 2, EFFORTS = [.55, .65, .8, 1];    // of the other ducks; they try harder each time they lose

export class SkatingGame extends Ride {
  labels = ['lap of 2', 'seconds', 'place'];

  constructor(page, scene, settings, look, lookData) {
    super(page);
    this.world = new Rink(page.mujoco, scene, settings, page.robot);
    this.track = new Oval(settings.track);
    this.racers = this.world.riders.map(() => new Racer(this.track, settings.racer));
    this.view = new RideView(page.garden.view, this.world, look, lookData, {
      paints: [{ red: 0xe8402a }, { red: 0x119aa0 }, { red: 0xb34fc4 }],
      camera: () => { const [x, y, yaw] = this.world.riders[0].pose; return { at: [x, y, .12], heading: yaw, far: .75, up: .46 }; } });
    const { straight, radius, halfWidth } = this.track;
    ground(this.view.scene, straight + 2 * radius + 1.6, 2 * radius + 1.6, (g) => {
      const loop = (wide, style, dash = []) => {
        g.beginPath();
        for (let s = 0; s < this.track.length; s += .03) g.lineTo(...this.track.point(s));
        g.closePath();
        g.lineWidth = wide;
        g.strokeStyle = style;
        g.setLineDash(dash);
        g.stroke();
      };
      loop(2 * halfWidth + .12, '#fffdf4');
      loop(2 * halfWidth, '#4f86b8');
      loop(.015, '#fffdf4', [.12, .12]);
      for (let row = 0; row < 2; row++) for (let i = 0; i < 10; i++) {
        g.fillStyle = (row + i) % 2 ? '#24272c' : '#fffdf4';
        g.fillRect(.09 + .1 * row, -radius - halfWidth + .1 * i, .1, .1);
      }
    });
    this.level = 0;
  }

  restart() {
    if (this.won) this.level = Math.min(this.level + 1, EFFORTS.length - 1);
    this.world.start();
    this.entries = this.world.riders.map((_, i) => ({ travelled: 0, s: 0, down: 0, finished: 0, offset: .28 * (i - 1) }));
    this.entries.forEach((entry, i) => this.put(i, 0, entry.offset));
    this.world.mujoco.mj_forward(this.world.model, this.world.data);
    this.countdown = 3.6;
    this.time = 0;
    this.won = null;
  }

  put(i, s, offset) {
    this.world.place(i, this.track.point(s, offset));
    this.racers[i].reset(offset);
    Object.assign(this.entries[i], { s, offset, down: 0, speed: 0 });
  }

  play() {
    const { world, track, entries } = this;
    if (this.countdown > 0) {
      const count = Math.ceil(this.countdown);
      this.countdown -= DT;
      if (this.countdown <= 0) this.shout('Go!', .8);
      else if (count <= 3 && count !== this.count) this.shout(String(count), 1.1);
      this.count = count;
    }
    const going = this.countdown <= 0, [forward, left] = this.wish;
    if (going) this.time += DT;
    world.step(entries.map((entry, i) => {
      if (entry.down) return null;
      if (!going) return [0, 0];
      if (!i) return [entry.finished ? 0 : Math.max(0, forward), left];
      const [push, turn] = this.racers[i].act(world.riders[i].pose, entry.speed,
        entries.filter((other) => other !== entry).map((other) => ({ ...other, down: other.down > 0 })));
      return [entry.finished ? .3 : push * EFFORTS[this.level], turn];
    }));
    entries.forEach((entry, i) => {
      const [s, offset] = track.locate(world.riders[i].pose);
      entry.travelled += track.gap(entry.s, s);
      Object.assign(entry, { s, offset, speed: world.speed(i) });
      if (going && !entry.finished && entry.travelled >= LAPS * track.length) entry.finished = this.time;
      const out = Math.abs(offset) > track.halfWidth + .12;
      if (world.fallen(i) || out) {
        if (!entry.down && !i) this.quack();
        if ((entry.down += DT) > (out ? .3 : 1.5)) this.putBack(i);
      } else entry.down = 0;
    });
    if (this.won === null && entries.some(({ finished }) => finished)) {
      this.won = Boolean(entries[0].finished);
      this.quack(entries.findIndex(({ finished }) => finished));
      this.shout(this.won ? 'You win!' : 'Duck wins!', 3);
    }
  }

  // Back on its feet where it left the track, in the middle of whatever room there is.
  putBack(i) {
    const { track, entries } = this, { s } = entries[i];
    const room = (offset) => Math.min(...entries.map((other, j) => j === i ? 9
      : Math.hypot(track.gap(s, other.s), offset - other.offset)));
    this.put(i, s, [0, .3, -.3].reduce((best, offset) => room(offset) > room(best) + .05 ? offset : best));
  }

  get place() { return 1 + this.entries.filter(({ travelled }) => travelled > this.entries[0].travelled).length; }

  get numbers() {
    const [me] = this.entries;
    $('again').textContent = this.won === null ? 'Start over' : 'Race again';
    return [Math.min(LAPS, 1 + Math.max(0, Math.floor(me.travelled / this.track.length))), (me.finished || this.time).toFixed(1),
      ['1st', '2nd', '3rd'][this.place - 1]];
  }

  status() {
    const [me] = this.entries;
    if (this.won) return 'They want a rematch, and next time they will try harder.';
    if (this.won === false) return 'Hold ↑ and turn a little before each bend.';
    if (me.down) return 'It fell or left the rink. It will be put back.';
    if (this.time < 6) return 'It pushes both skates out and pulls them in again. No motors on the wheels.';
    return 'Skate on the inside of the bends. It is shorter.';
  }
}
