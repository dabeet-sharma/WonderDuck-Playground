// Every skill in the demo, in the order of the menu. To add one:
//   1. list its network in export_networks.py, and name it here under `nets`
//   2. a move on the garden's floor: add it to moves.js and to TRICKS in main.js
//      a skill with a scene of its own: put the scene in assets/ (export_skills.py), list the files under a part
//      name in build.mjs, and write a game with startOver, step, draw, hud and view, such as those in stunt-games.js
//   3. add an entry here and a 480x320 picture at pictures/ID.jpg
// The files of a part, and the networks, are downloaded when somebody opens the skill for the first time.

import { KartWorld } from './kart.js';
import { RaceGame } from './race-game.js';
import { RaceView } from './race-view.js';
import { Race } from './race.js';
import { BicycleGame, SkateboardGame, SkatingGame, SwingGame } from './rides.js';
import { BasketballGame, BeamGame, JumpRopeGame, LimboGame, LongJumpGame, PogoGame, StairsGame } from './stunt-games.js';

const text = (buffer) => new TextDecoder().decode(buffer), json = (buffer) => JSON.parse(text(buffer));
const ride = (Game) => (page, files) => new Game(page, text(files.scene), json(files.settings), json(files.look), files.lookData);

const race = (page, files) => {
  const contest = new Race(new KartWorld(page.mujoco, text(files.raceScene), json(files.race), page.robot));
  return new RaceGame(contest, new RaceView(page.garden.view, contest, json(files.kart), files.kartData), page.sounds, page.input);
};

const WALK = '<kbd>↑</kbd><kbd>↓</kbd> walk <kbd>←</kbd><kbd>→</kbd> turn <kbd>Q</kbd><kbd>E</kbd> sidestep';
const STEER = '<kbd>←</kbd><kbd>→</kbd> steer ', SPACE = '<kbd>Space</kbd> ';

// `garden` skills share the first scene. `act` is the label of the yellow button, which the space bar presses too.
export const SKILLS = [
  { id: 'mad', name: 'Getting mad', title: 'Don’t pick up the duck', garden: true, stick: true, keys: WALK },
  { id: 'soccer', name: 'Soccer', title: 'Score a goal', garden: true, stick: true, keys: WALK },
  { id: 'go-kart', name: 'Go-kart race', title: 'Race the duck', part: 'race', make: race, stick: true, road: true, act: 'Quack',
    keys: `<kbd>↑</kbd> pedal ${STEER}${SPACE}quack` },
  { id: 'front-flip', name: 'Front flip', title: 'Flip the duck', garden: true, stick: true, nets: ['flip'],
    act: 'Flip', keys: `${SPACE}flip ${WALK}` },
  { id: 'cartwheel', name: 'Cartwheel', title: 'Roll the duck', garden: true, stick: true, nets: ['cartwheel', 'cartwheel-left'],
    act: 'Cartwheel', keys: `${SPACE}cartwheel, to either side in turn ${WALK}` },
  { id: 'breakdance', name: 'Breakdance', title: 'Spin on its back', garden: true, stick: true, nets: ['breakdance'],
    act: 'Windmill', keys: `${SPACE}windmill ${WALK}` },
  { id: 'pirouette', name: 'Pirouette', title: 'Turn on one foot', garden: true, stick: true, nets: ['pirouette'],
    act: 'Pirouette', keys: `${SPACE}pirouette ${WALK}` },
  { id: 'headstand', name: 'Headstand', title: 'Stand on its head', garden: true, stick: true, nets: ['headstand', 'headstand-down'],
    act: 'Headstand', keys: `${SPACE}up, and down again ${WALK}` },
  { id: 'moonwalk', name: 'Moonwalk', title: 'Glide backward', garden: true, stick: true, nets: ['moonwalk'],
    keys: '<kbd>↓</kbd> moonwalk <kbd>←</kbd><kbd>→</kbd> turn <kbd>↑</kbd> walk' },
  { id: 'running', name: 'Running', title: 'Run, duck', garden: true, stick: true, nets: ['run'],
    keys: '<kbd>↑</kbd> run <kbd>←</kbd><kbd>→</kbd> turn' },
  { id: 'long-jump', name: 'Long jump', title: 'Jump the gap', part: 'long-jump', make: ride(LongJumpGame), nets: ['run', 'long-jump'],
    act: 'Run', keys: `${SPACE}run and jump` },
  { id: 'jump-rope', name: 'Jump rope', title: 'Skip the rope', part: 'jump-rope', make: ride(JumpRopeGame), nets: ['jump-rope'],
    act: 'Start the rope', keys: `${SPACE}start the rope` },
  { id: 'limbo', name: 'Limbo', title: 'How low can it go?', part: 'limbo', make: ride(LimboGame), nets: ['limbo'],
    keys: 'It goes by itself. Drag to look around.' },
  { id: 'stairs', name: 'Stairs', title: 'Climb the stairs', part: 'stairs', make: ride(StairsGame), nets: ['stairs'], stick: true,
    keys: `<kbd>↑</kbd> climb ${STEER}` },
  { id: 'balance-beam', name: 'Balance beam', title: 'Walk the beam', part: 'balance-beam', make: ride(BeamGame), nets: ['balance-beam'],
    act: 'Walk', keys: `${SPACE}walk, and stop` },
  { id: 'pogo-stick', name: 'Pogo stick', title: 'Bounce on a pogo stick', part: 'pogo-stick', make: ride(PogoGame),
    nets: ['pogo', 'pogo-still'], act: 'Bounce', keys: `${SPACE}bounce, and stop` },
  { id: 'basketball', name: 'Basketball', title: 'Balance on a ball', part: 'basketball', make: ride(BasketballGame),
    nets: ['basketball-steer', 'basketball-down'], stick: true, act: 'Step down',
    keys: `<kbd>↑</kbd><kbd>↓</kbd> roll <kbd>←</kbd><kbd>→</kbd> turn <kbd>Q</kbd><kbd>E</kbd> sideways ${SPACE}step down` },
  { id: 'swing', name: 'Swing', title: 'Swing higher', part: 'swing', make: ride(SwingGame), act: 'Stop swinging',
    keys: `${SPACE}stop or go on` },
  { id: 'bicycle', name: 'Bicycle', title: 'Ride a bicycle', part: 'bicycle', make: ride(BicycleGame), stick: true, road: true,
    act: 'Push it', keys: `${STEER}<kbd>↓</kbd> slower ${SPACE}push it` },
  { id: 'skateboard', name: 'Skateboard', title: 'Ride through the gates', part: 'skateboard', make: ride(SkateboardGame), stick: true,
    road: true, keys: `${STEER}by leaning` },
  { id: 'roller-skating', name: 'Roller skating race', title: 'Race on skates', part: 'skating', make: ride(SkatingGame), stick: true,
    road: true, keys: `<kbd>↑</kbd> skate ${STEER}` },
];
