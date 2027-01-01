// Loads the files, reads the controls and keeps the score.

import loadMujoco from '@mujoco/mujoco';
import { Autopilot, gaze, toRobot } from './autopilot.js';
import { CONTROL_DT, Duck } from './duck.js';
import { Network } from './network.js';
import { View } from './scene.js';
import { SKILLS } from './skills.js';

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const GOAL_LINE = 1.535, GOAL_HALF = .25;   // the whole ball over the line
const HAND_SPEED = .9, HAND_TURN = 3.5;     // m/s, rad/s
const RUN = 1.6;                            // m/s asked for; the duck reaches about 1.1
const CARRY = .16;                          // m
const FACE = Math.PI - .55;                 // the first view, from the front

const fileList = fetch('files.json').then((response) => response.json());

// Fetches the files of some parts of the page and reports how far it is, from 0 to 1.
async function download(parts, progress) {
  const files = (await fileList).filter((file) => parts.includes(file.part));
  const total = files.reduce((sum, file) => sum + file.bytes, 0);
  let received = 0;
  const load = async ({ name, url, gzip, base64 }) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    let body = response.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        received += chunk.length;
        progress(Math.min(1, received / total));
        controller.enqueue(chunk);
      },
    }));
    if (gzip) body = body.pipeThrough(new DecompressionStream('gzip'));
    const data = await new Response(body).arrayBuffer();
    return [name, base64 ? Uint8Array.from(atob(JSON.parse(text(data))), (c) => c.charCodeAt(0)).buffer : data];
  };
  return Object.fromEntries(await Promise.all(files.map(load)));
}

const text = (buffer) => new TextDecoder().decode(buffer);

class Sounds {
  constructor(clips) { this.clips = clips; this.on = true; }

  // Browsers allow sound only after the first touch or key press.
  async unlock() {
    if (this.context) return this.context.resume();
    this.context = new AudioContext();
    this.buffers = await Promise.all(this.clips.map((clip) => this.context.decodeAudioData(clip.slice(0))));
  }

  quack() {
    if (!this.on || !this.buffers) return;
    this.playing?.stop();
    const source = this.playing = this.context.createBufferSource(), gain = this.context.createGain();
    source.buffer = this.buffers[Math.floor(Math.random() * this.buffers.length)];
    gain.gain.value = .5;
    source.connect(gain).connect(this.context.destination);
    source.start();
  }

  // The kart's motors, higher the faster it goes.
  hum(speed) {
    if (!this.context || !this.on && !this.motor) return;
    if (!this.motor) {
      const wave = this.context.createOscillator(), soft = this.context.createBiquadFilter();
      const gain = this.context.createGain();
      wave.type = 'sawtooth';
      soft.frequency.value = 420;
      gain.gain.value = 0;
      wave.connect(soft).connect(gain).connect(this.context.destination);
      wave.start();
      this.motor = { wave, gain };
    }
    const now = this.context.currentTime, loud = this.on && speed > .03 ? .05 : 0;
    this.motor.wave.frequency.setTargetAtTime(70 + 260 * Math.abs(speed), now, .05);
    this.motor.gain.gain.setTargetAtTime(loud, now, .05);
  }

  hush() { this.motor?.gain.gain.setTargetAtTime(0, this.context.currentTime, .05); }
}

// The moves on the garden's floor: the name in moves.js, the seconds until it should stand again, and what to say.
const TRICKS = {
  'front-flip': { move: 'flip', seconds: 3, says: 'It goes over its head and lands on its feet.' },
  cartwheel: { move: 'cartwheel', other: 'cartwheel-left', seconds: 3, says: 'It rolls sideways, right over its back.' },
  breakdance: { move: 'breakdance', seconds: 8, says: 'A windmill: it drops on its back, spins about four times and gets up again.' },
  pirouette: { move: 'pirouette', seconds: 3.4, says: 'One full turn on its left foot. It counts the turn with its gyro.' },
  headstand: { move: 'headstand', held: true, seconds: 6, says: 'It tips forward onto its head, stays there, and comes back the same way.' },
};

class Game {
  constructor(duck, view, sounds, input) {
    Object.assign(this, { duck, view, sounds, input, pilot: new Autopilot() });
    this.auto = false;
    this.best = null;
    this.kind = 'mad';
    duck.onSound = () => sounds.quack();
    this.startOver();
  }

  // What the garden is for: the id of one of the garden's skills in skills.js.
  set kind(kind) {
    this.doing = kind;
    this.trick = TRICKS[kind];
    this.runs = kind === 'running';
    this.glides = kind === 'moonwalk';
    this.plays = kind === 'mad' || kind === 'soccer';
    this.duck.pitch = this.view.pitch = this.plays;
    this.duck.grip = kind === 'pirouette';
    this.view.far = this.runs ? 1.15 : .95;
    this.labels = this.plays ? ['you', 'seconds', 'duck'] : this.runs ? ['km/h', 'metres', 'fastest']
      : this.glides ? ['cm/s', 'metres', 'fastest'] : ['landed', 'in a row', 'tries'];
  }

  startOver() {
    this.score = { yours: 0, ducks: 0 };
    this.tricks = { landed: 0, row: 0, tries: 0 };
    this.metres = this.fastest = this.speed = this.landing = this.shouting = this.side = 0;
    this.letGo();
    this.duck.reset(...this.home);
    this.duck.placeBall(...this.plays ? [.15, 0] : [0, 4]);
    this.newRound(false);
    this.view.look.set(this.home[0], 0, .14);
    this.view.heading = this.runs ? 0 : FACE;
    this.view.orbit = 0;
    this.chase = false;
    this.view.stepped(true);
    this.show();
  }

  get home() { return this.runs ? [-2.4, 0, 0] : [-.55, 0, 0]; }

  newRound(moveBall = true) {
    if (moveBall) {
      const [x, y] = this.duck.pose;
      let spot;
      do spot = [.7 * Math.random() - .1, Math.random() - .5]; while (Math.hypot(spot[0] - x, spot[1] - y) < .35);
      this.duck.placeBall(...spot);
      this.jump = true;
    }
    this.clock = 0;
    this.started = this.helped = this.auto;
    this.over = 0;
    this.pilot = new Autopilot();
  }

  show() {
    if (!this.plays) return;
    $('yours').textContent = this.score.yours;
    $('ducks').textContent = this.score.ducks;
    $('best').textContent = this.best ? `your best ${this.best.toFixed(1)}` : 'seconds';
  }

  shout(words) {
    $('shout').textContent = words;
    $('shout').classList.add('on');
  }

  // The person's hand.
  grab() {
    this.duck.hand.grab();
    this.wanted = [0, 0, CARRY];
    this.lowering = false;
    $('lift').setAttribute('aria-pressed', 'true');
    $('lift').textContent = 'Put it down';
  }

  letGo() {
    this.duck.hand.release();
    this.lowering = false;
    $('lift').setAttribute('aria-pressed', 'false');
    $('lift').textContent = 'Pick it up';
  }

  moveHand() {
    const { hand, pose } = this.duck;
    if (!hand.holding) return;
    const goal = this.lowering ? [hand.offset[0], hand.offset[1], -.004] : this.wanted;
    const step = goal.map((value, i) => value - hand.offset[i]), far = Math.hypot(...step);
    const reach = (this.lowering ? .3 : HAND_SPEED) * CONTROL_DT, share = far > reach ? reach / far : 1;
    hand.offset = hand.offset.map((value, i) => value + step[i] * share);
    // People turn the duck to look it in the eye.
    if (!this.lowering) {
      const turn = this.view.toCamera - pose[2], most = HAND_TURN * CONTROL_DT;
      hand.tilt[2] += clamp(.12 * Math.atan2(Math.sin(turn), Math.cos(turn)), -most, most);
    }
    if (this.lowering && far < .002) this.letGo();
  }

  drive() {
    const { keys, stick } = this.input, held = (...names) => names.some((name) => keys.has(name)) ? 1 : 0;
    const forward = held('ArrowUp', 'KeyW') - held('ArrowDown', 'KeyS') + stick[1];
    const turn = held('ArrowLeft', 'KeyA') - held('ArrowRight', 'KeyD') - stick[0];
    const left = held('KeyQ') - held('KeyE');
    if (this.runs) return [forward > .1 ? RUN * clamp(forward, .6, 1) : .22 * Math.min(forward, 0), 0, .8 * clamp(turn, -1, 1)];
    // Backward, the moonwalk network glides. It manages 13 cm/s and gentle turns.
    if (this.glides && forward < -.1) return [-.13, 0, .5 * clamp(turn, -1, 1)];
    return [forward > 0 ? .38 * Math.min(forward, 1) : .22 * Math.max(forward, -1), .2 * left, clamp(turn, -1, 1)];
  }

  step() {
    const { duck } = this, pose = duck.pose, ball = toRobot(duck.ballPosition, pose);
    // The standing network also gets it back on its feet, so wait for that.
    if (duck.fallen) this.down = 25;
    else if (duck.upright > .95 && duck.data.qpos[2] > .1) this.down = Math.max(0, (this.down ?? 0) - 1);
    let command = this.drive();
    if (command.some(Boolean)) {
      if (this.auto) this.setAuto(false);
      this.started = true;
    }
    if (this.auto && !this.over) command = this.pilot.command(ball, toRobot([1.58, 0], pose));
    this.chase = !duck.hand.holding && (this.chase || command.some(Boolean));
    const free = !duck.hand.holding && !this.down;
    duck.setVelocity(...free ? command : [0, 0, 0], this.runs ? 'run' : this.glides ? 'moonwalk' : 'walk');
    const [pitch, yaw] = this.plays && Math.abs(Math.atan2(ball[1], ball[0])) < 1.2 && Math.hypot(...ball) < 1.2 ? gaze(ball) : [0, 0];
    const head = duck.headOffset;
    duck.headOffset = [0, head[1] + .1 * (pitch - head[1]), head[2] + .1 * (yaw - head[2]), 0];
    this.moveHand();
    duck.step();
    if (this.plays) this.referee();
    else this.judge(pose);
    if (Math.hypot(duck.data.qpos[0], duck.data.qpos[1]) > (this.runs ? 4.6 : 3.6) || !Number.isFinite(duck.data.qpos[2])) {
      this.letGo();
      duck.reset(...this.home);
      this.view.heading = this.runs ? 0 : this.view.heading;
      this.jump = true;
    }
    this.view.stepped(this.jump);
    this.jump = false;
  }

  // The yellow button.
  act() {
    const { duck, trick } = this;
    if (trick.held && duck.move?.net === trick.move) {   // down from the headstand
      duck.finish();
      this.landing = trick.seconds;
      return;
    }
    // The cartwheel goes to either side in turn.
    const move = trick.other && this.side ? trick.other : trick.move;
    if (!duck.perform(move)) return;
    this.side = 1 - this.side;
    this.tricks.tries++;
    this.landing = trick.held ? 0 : trick.seconds;
    this.chase = false;
  }

  // Counts what was run or landed.
  judge([x, y]) {
    const { duck, tricks } = this;
    if (this.runs || this.glides) {
      const [nx, ny] = duck.pose, speed = Math.hypot(nx - x, ny - y) / CONTROL_DT;
      if (!duck.hand.holding && !this.down && speed < 3 && (this.runs || duck.label === 'moonwalk')) {
        this.speed += .05 * (speed - this.speed);
        if (this.speed > (this.runs ? .1 : .02)) this.metres += speed * CONTROL_DT;
        this.fastest = Math.max(this.fastest, this.speed);
      } else if (this.glides) this.speed *= .95;
    } else if (this.landing > 0) {
      this.landing -= CONTROL_DT;
      if (duck.hand.holding) this.landing = 0;
      else if (!duck.move && this.landing < this.trick.seconds - 1.6 && duck.upright > .95 && !this.down) {
        this.landing = 0;
        tricks.landed++;
        tricks.row++;
        this.shout('Landed!');
        this.shouting = 1;
        this.sounds.quack();
      } else if (this.landing <= 0) tricks.row = 0;
    }
    if (this.trick?.held) {
      const label = duck.move?.net === this.trick.move ? 'Come down' : 'Headstand';
      if ($('act').textContent !== label) $('act').textContent = label;
    }
    if (this.shouting > 0 && (this.shouting -= CONTROL_DT) <= 0) $('shout').classList.remove('on');
  }

  referee() {
    if (this.over) {
      this.over -= CONTROL_DT;
      if (this.over <= .4) $('shout').classList.remove('on');
      if (this.over <= 0) this.newRound();
      return;
    }
    if (this.started) this.clock += CONTROL_DT;
    const [x, y] = this.duck.ballPosition;
    if (x > GOAL_LINE && Math.abs(y) < GOAL_HALF) {
      this.score[this.helped ? 'ducks' : 'yours']++;
      if (!this.helped) this.best = Math.min(this.best ?? Infinity, this.clock);
      this.shout('Goal!');
      this.sounds.quack();
      this.over = 2.2;
      this.show();
    } else if (x > GOAL_LINE || x < -1.35 || Math.abs(y) > 1.35) {
      this.shout(x > GOAL_LINE ? 'Wide!' : 'Out!');
      this.over = 1.4;
    }
  }

  setAuto(on) {
    this.auto = on;
    if (on) this.helped = this.started = true;
    this.pilot = new Autopilot();
    $('auto').setAttribute('aria-pressed', String(on));
    $('auto').textContent = on ? 'Let me drive' : 'Let it play';
  }

  draw(blend, seconds) { this.view.draw(blend, seconds, this.chase); }

  status() {
    const { duck } = this;
    if (duck.mood === 'mad') return 'Its feet are off the ground, and it is mad.';
    if (duck.mood === 'sulking') return 'It gave up kicking. Now it is sulking.';
    if (duck.hand.holding) return 'You are holding the duck.';
    if (this.trick && duck.move?.net === 'headstand') return duck.move.up ? 'It balances on its head. Press again and it comes down.' : 'Over it goes.';
    if (this.trick && this.landing > 0) return 'Here it goes.';
    if (this.down) return 'It fell. Give it a moment to get up.';
    if (this.auto) return 'The duck is playing by itself.';
    if (this.runs) return 'A trained run: both feet leave the ground in every stride.';
    if (this.glides) return 'A trained moonwalk: the feet step forward and the duck slides back.';
    if (this.trick) return this.trick.says;
    if (this.doing === 'soccer') return 'Walk the ball into the goal, or let the duck do it.';
    return this.started ? 'Walk the ball into the goal.' : 'It hates that. Drag it off the ground and see.';
  }

  hud() {
    $('score').hidden = this.doing === 'mad' && !this.started && !this.score.yours && !this.score.ducks;
    if (this.plays) $('clock').textContent = this.clock.toFixed(1);
    else {
      const { landed, row, tries } = this.tricks;
      const numbers = this.runs ? [(3.6 * this.speed).toFixed(1), this.metres.toFixed(1), (3.6 * this.fastest).toFixed(1)]
        : this.glides ? [(100 * this.speed).toFixed(0), this.metres.toFixed(1), (100 * this.fastest).toFixed(0)] : [landed, row, tries];
      ['yours', 'clock', 'ducks'].forEach((id, i) => { $(id).textContent = numbers[i]; });
    }
    const status = this.status();
    if (status !== this.said) $('status').textContent = this.said = status;
    const { mood } = this.duck, bubble = $('bubble');
    bubble.hidden = mood === 'calm';
    if (bubble.hidden) return;
    const words = mood === 'mad' ? 'Put me down!' : 'Hmph.';
    if (bubble.textContent !== words) bubble.textContent = words;
    bubble.className = mood;
    const [x, y] = this.view.above() ?? [0, 0], half = bubble.offsetWidth / 2;
    bubble.style.transform = `translate(${clamp(x - half, 8, innerWidth - 2 * half - 8)}px, ${Math.max(y - 44, 8)}px)`;
  }
}

// `page.mode` is the game that the person is playing.
function controls(page) {
  const { input, sounds, garden } = page, { view, duck } = garden, canvas = $('view');
  const drives = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE']);
  addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || page.paused) return;
    if (event.code === 'Space' && page.skill.act && event.target.tagName !== 'BUTTON') { if (!event.repeat) page.mode.act(); }
    else if (drives.has(event.code)) input.keys.add(event.code);
    else return;
    event.preventDefault();
  });
  addEventListener('keyup', (event) => input.keys.delete(event.code));
  addEventListener('blur', () => input.keys.clear());
  for (const kind of ['pointerup', 'keydown']) addEventListener(kind, () => sounds.unlock(), { capture: true });

  let action = null, last = 0;
  const grabs = (event) => page.mode === garden && view.touches(event);
  canvas.addEventListener('pointerdown', (event) => {
    if (action) return;
    canvas.setPointerCapture(event.pointerId);
    action = { id: event.pointerId, what: grabs(event) ? 'carry' : 'look' };
    last = event.clientX;
    if (action.what === 'carry') garden.grab();
    canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointermove', (event) => {
    if (!action) {
      if (event.pointerType === 'mouse') canvas.style.cursor = grabs(event) ? 'grab' : '';
      return;
    }
    if (event.pointerId !== action.id) return;
    if (action.what === 'look') {
      page.mode.view.orbit -= (event.clientX - last) * .008;
      last = event.clientX;
    } else {
      const moved = view.drag(event);
      if (moved) garden.wanted = [clamp(moved[0], -1.5, 1.5), clamp(moved[1], -1.5, 1.5), clamp(moved[2], .05, .5)];
    }
  });
  const end = (event) => {
    if (event.pointerId !== action?.id) return;
    if (action.what === 'carry' && duck.hand.holding) garden.letGo();
    action = null;
    canvas.style.cursor = '';
  };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);

  const stick = $('stick'), knob = stick.firstElementChild;
  let thumb = null;
  const push = (x, y) => {
    const far = Math.max(1, Math.hypot(x, y));
    input.stick = [x / far, y / far].map((value) => Math.abs(value) < .15 ? 0 : value);
    knob.style.transform = `translate(${40 * x / far}px, ${-40 * y / far}px)`;
  };
  const read = (event) => {
    const box = stick.getBoundingClientRect(), radius = box.width / 2;
    push((event.clientX - box.left - radius) / (radius * .7), -(event.clientY - box.top - radius) / (radius * .7));
  };
  stick.addEventListener('pointerdown', (event) => {
    thumb = event.pointerId;
    stick.setPointerCapture(thumb);
    read(event);
  });
  stick.addEventListener('pointermove', (event) => { if (event.pointerId === thumb) read(event); });
  for (const kind of ['pointerup', 'pointercancel'])
    stick.addEventListener(kind, (event) => { if (event.pointerId === thumb) { thumb = null; push(0, 0); } });

  $('lift').onclick = () => { if (duck.hand.holding) garden.lowering = true; else garden.grab(); };
  $('auto').onclick = () => garden.setAuto(!garden.auto);
  $('act').onclick = () => page.mode.act();
  $('menu').onclick = () => page.openMenu();
  $('again').onclick = () => { if (page.mode === garden) garden.setAuto(false); page.mode.startOver(); };
  $('sound').onclick = () => {
    const on = sounds.on = !sounds.on;
    if (!on) { sounds.playing?.stop(); sounds.hush(); }
    $('sound').setAttribute('aria-pressed', String(on));
    $('sound').textContent = on ? 'Sound on' : 'Sound off';
  };
  $('about').onclick = () => { input.keys.clear(); sounds.hush(); $('info').showModal(); };
}

class Page {
  constructor(garden, sounds, input, mujoco, robot) {
    const { networks } = garden.duck;
    Object.assign(this, { garden, sounds, input, mujoco, robot, networks, mode: garden, skill: SKILLS[0], parts: {} });
    for (const skill of SKILLS) {
      const card = document.createElement('button'), name = document.createElement('span');
      const picture = Object.assign(new Image(480, 320), { src: `pictures/${skill.id}.jpg`, alt: '', loading: 'lazy' });
      name.textContent = skill.name;
      card.append(picture, name);
      card.onclick = () => this.open(skill, name);
      $('cards').append(card);
    }
  }

  get paused() { return $('info').open || $('skills').open; }

  openMenu() {
    this.input.keys.clear();
    this.sounds.hush();
    [...$('cards').children].forEach((card, i) => card.toggleAttribute('aria-current', SKILLS[i] === this.skill));
    $('skills').showModal();
  }

  // Downloads what a skill needs the first time, then shows it.
  async open(skill, label) {
    if (this.loading) return;
    try {
      const nets = (skill.nets ?? []).filter((name) => !this.networks[name]), scene = skill.part && !this.parts[skill.part];
      if (nets.length || scene) {
        this.loading = true;
        const files = await download([...nets.map((name) => `net-${name}`), ...scene ? [skill.part] : []],
          (share) => { label.textContent = `Loading ${Math.round(100 * share)}%`; });
        for (const name of nets) this.networks[name] = new Network(files[`net-${name}`]);
        if (scene) this.parts[skill.part] = skill.make(this, files);
      }
      label.textContent = skill.name;
      $('skills').close();
      this.show(skill);
    } catch (error) {
      console.error(error);
      label.textContent = 'Did not load. Try again';
    } finally { this.loading = false; }
  }

  show(skill) {
    const { garden } = this, mode = skill.garden ? garden : this.parts[skill.part];
    garden.letGo();
    garden.setAuto(false);
    this.sounds.hush();
    Object.assign(this, { skill, mode });
    if (skill.garden) garden.kind = skill.id;
    document.body.classList.toggle('road', Boolean(skill.road));
    for (const element of document.querySelectorAll('[data-for]')) element.hidden = !element.dataset.for.split(' ').includes(skill.id);
    $('title').textContent = skill.title;
    $('keys').innerHTML = skill.keys;
    $('stick').hidden = !skill.stick;
    $('act').hidden = !skill.act;
    $('act').textContent = skill.act ?? '';
    ['yours-label', 'best', 'ducks-label'].forEach((id, i) => { $(id).textContent = mode.labels[i]; });
    $('again').textContent = 'Start over';
    $('shout').classList.remove('on');
    $('bubble').hidden = true;
    $('score').hidden = false;
    document.activeElement?.blur();    // so that the space bar plays
    garden.said = null;
    history.replaceState(null, '', skill === SKILLS[0] ? location.pathname + location.search : `#${skill.id}`);
    mode.startOver();
  }
}

async function main() {
  const files = await download(['duck'], (share) => { $('progress').value = share; });
  $('loaded').textContent = 'Standing it up';
  const mujoco = await loadMujoco({ wasmBinary: files.engine }), robot = JSON.parse(text(files.robot));
  const networks = { stand: new Network(files['net-stand']), walk: new Network(files['net-walk']) };
  const duck = new Duck(mujoco, text(files.scene), robot, networks);
  const view = new View($('view'), JSON.parse(text(files.shell)), files.shellData, duck);
  const quacks = Object.keys(files).filter((name) => name.startsWith('quack')).map((name) => files[name]);
  const sounds = new Sounds(quacks), input = { keys: new Set(), stick: [0, 0] };
  const page = new Page(new Game(duck, view, sounds, input), sounds, input, mujoco, robot);
  controls(page);
  // A link such as #swing opens that skill.
  const asked = SKILLS.find(({ id }) => `#${id}` === location.hash);
  page.show(SKILLS[0]);
  if (asked) await page.open(asked, $('loaded'));
  $('loading').remove();
  let before = performance.now(), owed = 0;
  const frame = (now) => {
    // The first frame can carry a time from before the page had finished loading.
    const seconds = Math.min(Math.max(now - before, 0) / 1000, .1);
    before = now;
    if (!page.paused) owed += seconds;
    while (owed >= CONTROL_DT) {
      owed -= CONTROL_DT;
      page.mode.step();
    }
    page.mode.draw(owed / CONTROL_DT, seconds);
    page.mode.hud();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  window.demo = page;
}

main().catch((error) => {
  console.error(error);
  const loading = $('loading');
  if (loading) {
    $('progress').remove();
    $('loaded').textContent = 'The duck could not start here. Try a recent version of Chrome, Edge, Firefox or Safari.';
  }
});
