// The jump rope, limbo, long jump, pogo stick, basketball and stairs as games.

import { CONTROL_DT as DT } from './duck.js';
import { RideView, ground } from './ride-view.js';
import { Ride } from './rides.js';
import { Basketball, Beam, JumpRope, Limbo, LongJump, Pogo, Stairs } from './stunts.js';

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const cm = (metres, digits = 0) => (100 * metres).toFixed(digits);

class StuntGame extends Ride {
  // `Stunt` is the class from stunts.js; the rest is as for the rides.
  constructor(Stunt, page, scene, settings, look, lookData, camera, options = {}) {
    super(page);
    this.stunt = new Stunt(page.mujoco, scene, settings, page.robot, page.networks);
    this.world = this.duck = this.stunt.duck;
    this.view = new RideView(page.garden.view, this.world, look, lookData, { camera: () => camera(this), ...options });
    this.best = 0;
  }

  // A round patch of sand or a mat under the duck.
  mat(colour, width = 1.6, height = 1.2, x = 0) {
    ground(this.view.scene, width + .2, height + .2, (g) => {
      g.fillStyle = colour;
      g.beginPath();
      g.ellipse(x, 0, width / 2, height / 2, 0, 0, 7);
      g.fill();
    }, { x });
  }

  // Start again by itself, `seconds` after something went wrong or right.
  later(seconds, what = () => this.startOver()) {
    this.waiting = { left: seconds, what };
  }

  play() {
    if (this.waiting && (this.waiting.left -= DT) <= 0) {
      const { what } = this.waiting;
      this.waiting = null;
      what();
    }
    this.turn();
  }
}

export class JumpRopeGame extends StuntGame {
  labels = ['skips', 'best', 'rounds'];

  constructor(...files) {
    super(JumpRope, ...files, () => ({ at: [0, 0, .16], heading: 2.5, far: 1.25, up: .42, free: true }));
    this.mat('#ead9a8', 1.5, 1.3);
  }

  restart() {
    this.stunt.reset();
    this.waiting = null;
    this.rounds = 0;
    this.counted = true;
    $('act').textContent = 'Start the rope';
  }

  act() {
    const { stunt } = this;
    if (stunt.turning || stunt.skipping || this.waiting) return;
    stunt.start(10);
    if (stunt.turning) { this.rounds++; this.counted = false; }
  }

  turn() {
    const { stunt } = this, before = stunt.touched;
    stunt.step();
    this.best = Math.max(this.best, stunt.skips);
    if (stunt.touched && !before) {
      this.shout('Tripped!');
      this.quack();
      this.later(2.5, () => { const { rounds } = this; this.startOver(); this.rounds = rounds; });
    } else if (!this.counted && !stunt.turning && !stunt.skipping && !stunt.touched) {
      this.counted = true;
      if (stunt.skips === 10) { this.shout('Ten!'); this.quack(); }
    }
  }

  get numbers() { return [this.stunt.skips, this.best, this.rounds]; }

  status() {
    const { stunt } = this;
    if (stunt.touched) return 'The rope caught a foot. It gets another go.';
    if (stunt.turning) return 'It is told where the rope is, and hops a moment before it comes round.';
    if (stunt.skipping) return 'The rope has parked. It lands and stands.';
    return 'A machine turns the rope, because the duck has no arms. Start it for ten skips.';
  }
}

const BARS = [.20, .18, .16, .15, .14, .135, .13];

export class LimboGame extends StuntGame {
  labels = ['bar, cm', 'lowest', 'passes'];

  constructor(...files) {
    super(Limbo, ...files, (game) => {
      const [x] = game.duck.pose;
      return { at: [clamp(x, .2, .8), 0, .14], heading: 2.2, far: 1.15, up: .3, free: true };
    });
    this.mat('#ead9a8', 2.2, 1.2, .5);
    this.lowest = null;
  }

  restart() {
    this.waiting = null;
    this.level = this.passes = 0;
    this.stunt.reset(BARS[0]);
  }

  turn() {
    const { stunt } = this, before = stunt.touched;
    if (this.waiting) return stunt.duck.step();
    stunt.step();
    if (stunt.touched && !before) {
      this.shout('Touched!');
      this.quack();
      this.later(2.4, () => { const { passes } = this; this.startOver(); this.passes = passes; });
    } else if (stunt.done) {
      if (stunt.passed) {
        this.passes++;
        this.lowest = Math.min(this.lowest ?? 1, stunt.height);
        this.shout(this.level === BARS.length - 1 ? 'Lowest!' : 'Under!');
        this.level = Math.min(this.level + 1, BARS.length - 1);
      }
      this.later(1.2, () => this.stunt.reset(BARS[this.level]));
    }
    return null;
  }

  get numbers() { return [cm(this.stunt.height, 1).replace('.0', ''), this.lowest ? cm(this.lowest, 1).replace('.0', '') : '–', this.passes]; }

  status() {
    const { stunt } = this;
    if (stunt.touched) return 'It touched the bar. Back to the first height.';
    if (stunt.stopped !== null) return 'Through. It unfolds and stands up.';
    if (stunt.allowed < stunt.settings.tall - .005) return 'It folds its legs and tucks its head to get under.';
    return 'It stands 29.5 cm tall. The bar comes down after every pass, to 13 cm.';
  }
}

export class LongJumpGame extends StuntGame {
  labels = ['gap, cm', 'longest', 'jumps'];

  constructor(...files) {
    super(LongJump, ...files, (game) => {
      const [x, y] = game.duck.pose;
      return { at: [x + .15, y, .2], heading: .95, far: 1.35, up: .5 };
    }, { bushes: (i) => [(i * .618 % 1) * 12 - 3, (i % 2 ? 1 : -1) * (2.2 + 3 * ((i * .414) % 1))], paints: [{ wood: 0xc8643c }] });
    // Sand in the gap.
    const { runUp } = this.stunt.settings;
    ground(this.view.scene, .6, 3, (g) => { g.fillStyle = '#e6d3a0'; g.fillRect(runUp - .1, -1.5, .6, 3); }, { x: runUp + .2 });
    this.longest = 0;
  }

  restart() {
    this.waiting = null;
    this.jumps = 0;
    this.again(this.stunt.settings.first);
  }

  again(width) {
    this.stunt.reset(width);
    this.judged = false;
    $('act').textContent = 'Run';
  }

  act() {
    if (this.waiting || this.stunt.going) return;
    this.stunt.go();
    this.jumps++;
  }

  turn() {
    const { stunt } = this;
    stunt.step();
    if (!stunt.done || this.judged) return;
    this.judged = true;
    const { width } = stunt, { jumps } = this;
    if (stunt.cleared) {
      this.longest = Math.max(this.longest, width);
      this.shout('Cleared!');
      this.quack();
    } else this.shout(stunt.crossed === null ? 'Short!' : 'Oops!');
    this.later(1.6, () => { this.again(stunt.cleared ? Math.min(width + .02, .3) : Math.max(width - .02, stunt.settings.first)); this.jumps = jumps; this.view.settle(); });
  }

  get numbers() { return [cm(this.stunt.width), this.longest ? cm(this.longest) : '–', this.jumps]; }

  status() {
    const { stunt } = this;
    if (stunt.done) return stunt.cleared ? 'Over. The gap gets 2 cm wider.' : 'Not this time. The gap gets 2 cm narrower.';
    if (!stunt.going) return 'A run-up of 1.5 m, then a gap. It is told where the gap is and how wide.';
    if (stunt.crossed !== null) return 'Over. Now it has to stop and stand.';
    return stunt.begin === Infinity ? 'It runs at the gap.' : 'The jump network times the last steps and leaps.';
  }
}

export class PogoGame extends StuntGame {
  labels = ['hops', 'last hop, cm', 'highest'];

  constructor(...files) {
    super(Pogo, ...files, (game) => {
      const [x, y] = game.duck.pose;
      return { at: [x, y, .2], heading: 2.4, far: 1.05, up: .4, free: true };
    });
    this.mat('#c9ced3', 1.8, 1.8);
  }

  restart() {
    this.waiting = null;
    this.stunt.reset();
    this.fell = false;
    $('act').textContent = 'Bounce';
  }

  act() {
    const { stunt } = this;
    if (stunt.fell) return;
    stunt.bounce = !stunt.bouncing || stunt.stopping;
    $('act').textContent = stunt.bouncing && !stunt.stopping ? 'Stop' : 'Bounce';
  }

  turn() {
    const { stunt } = this, wasBouncing = stunt.bouncing;
    stunt.step();
    this.best = Math.max(this.best, stunt.top);
    if (wasBouncing && !stunt.bouncing) $('act').textContent = 'Bounce';
    if (stunt.fell && !this.fell) {
      this.fell = true;
      this.shout('Oops!');
      this.quack();
      this.later(2.6);
    }
  }

  get numbers() { return [this.stunt.hops, cm(this.stunt.top, 1), cm(this.best, 1)]; }

  status() {
    const { stunt } = this;
    if (stunt.fell) return 'It tipped over. On this stick about one stop in twelve goes wrong.';
    if (stunt.stopping) return 'It keeps bouncing until it is upright, then holds still.';
    if (stunt.bouncing) return 'Its feet are strapped to the pegs. It pumps the spring with its legs and steers the tip under itself.';
    return 'One network holds it still on the stick. Another one bounces.';
  }
}

export class BasketballGame extends StuntGame {
  labels = ['seconds', 'metres rolled', 'longest'];

  constructor(...files) {
    super(Basketball, ...files, (game) => {
      const [x, y] = game.stunt.ballPlace, [, , yaw] = game.duck.pose;
      return { at: [x, y, .26], heading: game.stunt.state === 'on' ? yaw + .5 : game.view.heading, far: 1.3, up: .5, free: game.stunt.state !== 'on' };
    }, { bushes: (i) => { const far = 6 + 3 * ((i * .618) % 1), angle = 2.399963 * i; return [far * Math.cos(angle), far * Math.sin(angle)]; } });
    this.mat('#c9ced3', 9, 9);
  }

  restart() {
    this.waiting = null;
    this.stunt.reset();
    this.fell = false;
    $('act').textContent = 'Step down';
  }

  act() {
    const { stunt } = this;
    if (stunt.state === 'on') {
      stunt.getOff();
      $('act').textContent = 'Back on the ball';
    } else if (!this.waiting) this.startOver();
  }

  turn() {
    const { stunt } = this, [forward, left] = this.wish, { keys } = this.input;
    const aside = (keys.has('KeyQ') ? 1 : 0) - (keys.has('KeyE') ? 1 : 0);
    stunt.step(.15 * forward, .1 * aside, .5 * left);
    this.best = Math.max(this.best, stunt.time);
    const [x, y] = stunt.ballPlace;
    if (stunt.state === 'fell' && !this.fell) {
      this.fell = true;
      this.shout('Oops!');
      this.quack();
      this.later(3);
    } else if (stunt.state === 'on' && Math.hypot(x, y) > 4) this.startOver();
  }

  get numbers() { return [this.stunt.time.toFixed(1), this.stunt.path.toFixed(1), this.best.toFixed(1)]; }

  status() {
    const { state } = this.stunt;
    if (state === 'fell') return 'It fell off. Someone puts it back on the ball.';
    if (state === 'off') return 'It stepped down. The ball rolls away.';
    return 'It stands on a basketball and walks on the spot to roll it. Steer it slowly, or tell it to step down.';
  }
}

export class StairsGame extends StuntGame {
  labels = ['step', 'highest', 'tops'];

  constructor(...files) {
    super(Stairs, ...files, (game) => {
      const [x, y] = game.duck.pose, z = game.duck.height;
      return { at: [x + .1, y, z + .04], heading: .7, far: 1.15, up: z + .32 };
    }, { bushes: (i) => [(i * .618 % 1) * 9 - 3, (i % 2 ? 1 : -1) * (1.6 + 3 * ((i * .414) % 1))] });
    this.tops = 0;
  }

  restart() {
    this.waiting = null;
    this.stunt.reset();
    this.judged = false;
  }

  turn() {
    const { stunt } = this, [forward, left] = this.wish;
    stunt.step(this.judged ? 0 : .2 * Math.max(forward, 0), .6 * left);
    this.best = Math.max(this.best, stunt.highest);
    if (this.judged) return;
    if (stunt.top) {
      this.tops++;
      this.shout('Top!');
      this.quack();
    } else if (stunt.fell || stunt.out) this.shout('Oops!');
    else return;
    this.judged = true;
    this.later(stunt.top ? 2.5 : 2);
  }

  get numbers() { return [this.stunt.tread, this.best, this.tops]; }

  status() {
    const { stunt } = this;
    if (stunt.top) return 'Up. Eight steps without seeing one of them.';
    if (stunt.fell) return 'It fell. It gets another go.';
    if (stunt.out) return 'That was the edge. Back to the start.';
    return stunt.tread ? 'It cannot see the steps. It feels them with its feet and lifts its legs higher.' : 'Walk it up the stairs. Each step is 3 cm high, a quarter of its leg.';
  }
}

export class BeamGame extends StuntGame {
  labels = ['cm walked', 'longest', 'crossings'];

  constructor(...files) {
    super(Beam, ...files, (game) => {
      const [x, y] = game.duck.pose;
      return { at: [x + .05, y, .2], heading: 2.2, far: 1.05, up: .42 };
    }, { bushes: (i) => [(i * .618 % 1) * 9 - 3, (i % 2 ? 1 : -1) * (1.6 + 3 * ((i * .414) % 1))], paints: [{ red: 0xb8854f, wood: 0xb8854f }] });
    this.mat('#ead9a8', 2.6, 1.2, .7);
    this.crossings = 0;
  }

  restart() {
    this.waiting = null;
    this.stunt.reset();
    this.going = this.judged = false;
    $('act').textContent = 'Walk';
  }

  act() {
    if (this.judged) return;
    this.going = !this.going;
    $('act').textContent = this.going ? 'Stop' : 'Walk';
  }

  turn() {
    const { stunt } = this;
    stunt.step(this.going);
    this.best = Math.max(this.best, Math.min(stunt.x, stunt.settings.finish));
    if (this.judged || !stunt.fell && !stunt.done) return;
    this.judged = true;
    if (stunt.fell) this.shout('Oops!');
    else { this.crossings++; this.shout('Across!'); }
    this.quack();
    this.later(2.2);
  }

  get numbers() { return [cm(Math.max(this.stunt.x, 0)), cm(this.best), this.crossings]; }

  status() {
    const { stunt } = this;
    if (stunt.fell) return 'It stepped off. Someone puts it back on the beam.';
    if (stunt.arrived) return 'Across. It stops before the end and stands still.';
    if (this.going) return 'One foot in front of the other. It is told how far off the middle it is.';
    return 'The beam is 5 cm wide, narrower than the duck’s normal stance. Tell it to walk, and stop it whenever you like.';
  }
}
