// Every skill in the demo, in the order of the menu. To add one:
//   1. put its scene in assets/ (export_skills.py) and list the files under a part name in build.mjs
//   2. write a game with startOver, step, draw, hud and view, such as the ones in rides.js
//   3. add an entry here and a 480x320 picture at pictures/ID.jpg
// Files of a part are downloaded when somebody opens the skill for the first time.

import { KartWorld } from './kart.js';
import { RaceGame } from './race-game.js';
import { RaceView } from './race-view.js';
import { Race } from './race.js';
import { BicycleGame, SkateboardGame, SkatingGame, SwingGame } from './rides.js';

const text = (buffer) => new TextDecoder().decode(buffer), json = (buffer) => JSON.parse(text(buffer));
const ride = (Game) => (page, files) => new Game(page, text(files.scene), json(files.settings), json(files.look), files.lookData);

const race = (page, files) => {
  const contest = new Race(new KartWorld(page.mujoco, text(files.raceScene), json(files.race), page.robot));
  return new RaceGame(contest, new RaceView(page.garden.view, contest, json(files.kart), files.kartData), page.sounds, page.input);
};

const learnMoves = (page, files) => { page.garden.duck.learn(page.robot.moves, files.moves); return page.garden; };

const WALK = '<kbd>↑</kbd><kbd>↓</kbd> walk <kbd>←</kbd><kbd>→</kbd> turn <kbd>Q</kbd><kbd>E</kbd> sidestep';
const STEER = '<kbd>←</kbd><kbd>→</kbd> steer ', SPACE = '<kbd>Space</kbd> ';

// `garden` skills share the first scene. `act` is the label of the yellow button, which the space bar presses too.
export const SKILLS = [
  { id: 'mad', name: 'Getting mad', title: 'Don’t pick up the duck', garden: true, stick: true, keys: WALK },
  { id: 'soccer', name: 'Soccer', title: 'Score a goal', garden: true, stick: true, keys: WALK },
  { id: 'go-kart', name: 'Go-kart race', title: 'Race the duck', part: 'race', make: race, stick: true, road: true, act: 'Quack',
    keys: `<kbd>↑</kbd> pedal ${STEER}${SPACE}quack` },
  { id: 'front-flip', name: 'Front flip', title: 'Flip the duck', garden: true, stick: true, part: 'moves', make: learnMoves,
    act: 'Flip', keys: `${SPACE}flip ${WALK}` },
  { id: 'cartwheel', name: 'Cartwheel', title: 'Roll the duck', garden: true, stick: true, part: 'moves', make: learnMoves,
    act: 'Cartwheel', keys: `${SPACE}cartwheel ${WALK}` },
  { id: 'running', name: 'Running', title: 'Run, duck', garden: true, stick: true, part: 'moves', make: learnMoves,
    keys: '<kbd>↑</kbd> run <kbd>←</kbd><kbd>→</kbd> turn' },
  { id: 'swing', name: 'Swing', title: 'Swing higher', part: 'swing', make: ride(SwingGame), act: 'Stop swinging',
    keys: `${SPACE}stop or go on` },
  { id: 'bicycle', name: 'Bicycle', title: 'Ride a bicycle', part: 'bicycle', make: ride(BicycleGame), stick: true, road: true,
    act: 'Push it', keys: `${STEER}<kbd>↓</kbd> slower ${SPACE}push it` },
  { id: 'skateboard', name: 'Skateboard', title: 'Ride through the gates', part: 'skateboard', make: ride(SkateboardGame), stick: true,
    road: true, keys: `${STEER}by leaning` },
  { id: 'roller-skating', name: 'Roller skating race', title: 'Race on skates', part: 'skating', make: ride(SkatingGame), stick: true,
    road: true, keys: `<kbd>↑</kbd> skate ${STEER}` },
];
