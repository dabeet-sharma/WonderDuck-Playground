// Loads the files, reads the controls and keeps the score.

import loadMujoco from '@mujoco/mujoco';
import { Autopilot, gaze, toRobot } from './autopilot.js';
import { CONTROL_DT, Duck } from './duck.js';
import { KartWorld } from './kart.js';
import { RaceGame } from './race-game.js';
import { RaceView } from './race-view.js';
import { Race } from './race.js';
import { View } from './scene.js';

const $ = (id) => document.getElementById(id);
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const GOAL_LINE = 1.535, GOAL_HALF = .25;   // the whole ball over the line
const HAND_SPEED = .9, HAND_TURN = 3.5;     // m/s, rad/s
const CARRY = .16;                          // m
const FACE = Math.PI - .55;                 // the first view, from the front

const fileList = fetch('files.json').then((response) => response.json());

// Fetches the files of one part of the page and reports how far it is, from 0 to 1.
async function download(part, progress) {
  const files = (await fileList).filter((file) => file.part === part);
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

class Game {
  constructor(duck, view, sounds, input) {
    Object.assign(this, { duck, view, sounds, input, pilot: new Autopilot() });
    this.auto = false;
    this.best = null;
    this.say = '';
    duck.onSound = () => sounds.quack();
    this.startOver();
  }

  startOver() {
    this.score = { yours: 0, ducks: 0 };
    this.letGo();
    this.duck.reset(-.55, 0, 0);
    this.duck.placeBall(.15, 0);
    this.newRound(false);
    this.view.look.set(-.55, 0, .14);
    this.view.heading = FACE;
    this.view.orbit = 0;
    this.chase = false;
    this.view.stepped(true);
    this.show();
  }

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
    duck.setVelocity(...free ? command : [0, 0, 0]);
    const [pitch, yaw] = Math.abs(Math.atan2(ball[1], ball[0])) < 1.2 && Math.hypot(...ball) < 1.2 ? gaze(ball) : [0, 0];
    const head = duck.headOffset;
    duck.headOffset = [0, head[1] + .1 * (pitch - head[1]), head[2] + .1 * (yaw - head[2]), 0];
    this.moveHand();
    duck.step();
    this.referee();
    if (Math.hypot(duck.data.qpos[0], duck.data.qpos[1]) > 3.6 || !Number.isFinite(duck.data.qpos[2])) {
      this.letGo();
      duck.reset(-.55, 0, 0);
      this.jump = true;
    }
    this.view.stepped(this.jump);
    this.jump = false;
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
    if (this.down) return 'It fell. Give it a moment to get up.';
    if (this.auto) return 'The duck is playing by itself.';
    return this.started ? 'Walk the ball into the goal.' : 'It hates that. Drag it off the ground and see.';
  }

  hud() {
    $('score').hidden = !this.started && !this.score.yours && !this.score.ducks;
    $('clock').textContent = this.clock.toFixed(1);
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

// `page.mode` is what the person is playing: the duck in the garden or the race.
function controls(page) {
  const { input, sounds, garden } = page, { view, duck } = garden, canvas = $('view');
  const drives = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE']);
  addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || $('info').open) return;
    if (event.code === 'Space' && page.mode === page.racing && event.target.tagName !== 'BUTTON' && !event.repeat) input.horn = true;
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
  $('horn').onclick = () => { input.horn = true; };
  $('race').onclick = () => page.toggle();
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
    Object.assign(this, { garden, sounds, input, mujoco, robot, mode: garden });
  }

  // Between the garden and the race. The race is downloaded the first time.
  async toggle() {
    const button = $('race');
    if (this.mode === this.garden && !this.racing) {
      button.disabled = true;
      try {
        const files = await download('race', (share) => { button.textContent = `Loading ${Math.round(100 * share)}%`; });
        const world = new KartWorld(this.mujoco, text(files.raceScene), JSON.parse(text(files.race)), this.robot);
        const race = new Race(world);
        this.racing = new RaceGame(race, new RaceView(this.garden.view, race, JSON.parse(text(files.kart)), files.kartData),
          this.sounds, this.input);
      } catch (error) {
        console.error(error);
        button.textContent = 'The race did not load. Try again';
        return;
      } finally { button.disabled = false; }
      this.show(this.racing);
    } else this.show(this.mode === this.garden ? this.racing : this.garden);
  }

  show(mode) {
    const racing = mode === this.racing;
    this.garden.letGo();
    this.garden.setAuto(false);
    this.sounds.hush();
    this.mode = mode;
    document.body.classList.toggle('racing', racing);
    $('race').textContent = racing ? 'Back to the garden' : 'Race go-karts';
    $('title').textContent = racing ? 'Race the duck' : 'Don’t pick up the duck';
    $('yours-label').textContent = racing ? 'lap of 3' : 'you';
    $('ducks-label').textContent = racing ? 'place' : 'duck';
    $('again').textContent = 'Start over';
    $('shout').classList.remove('on');
    $('bubble').hidden = true;
    $('score').hidden = false;
    document.activeElement?.blur();    // so that the space bar quacks
    this.garden.said = null;
    if (racing) mode.startOver();
    else { this.garden.show(); this.garden.view.stepped(true); }
  }
}

async function main() {
  const files = await download('duck', (share) => { $('progress').value = share; });
  $('loaded').textContent = 'Standing it up';
  const mujoco = await loadMujoco({ wasmBinary: files.engine }), robot = JSON.parse(text(files.robot));
  const duck = new Duck(mujoco, text(files.scene), robot, files.networks);
  const view = new View($('view'), JSON.parse(text(files.shell)), files.shellData, duck);
  const quacks = Object.keys(files).filter((name) => name.startsWith('quack')).map((name) => files[name]);
  const sounds = new Sounds(quacks), input = { keys: new Set(), stick: [0, 0], horn: false };
  const page = new Page(new Game(duck, view, sounds, input), sounds, input, mujoco, robot);
  controls(page);
  $('loading').remove();
  let before = performance.now(), owed = 0;
  const frame = (now) => {
    // The first frame can carry a time from before the page had finished loading.
    const seconds = Math.min(Math.max(now - before, 0) / 1000, .1);
    before = now;
    if (!$('info').open) owed += seconds;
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
