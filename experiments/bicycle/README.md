# Riding a bicycle

WonderDuck pedals a [small printed bicycle](../../hardware/bicycle/README.md), keeps it upright and steers it with its head.

**Status:** works in simulation with a written program; nothing is trained. The bicycle has not been built, and
nothing has run on a real robot.

[![The duck riding its bicycle in simulation](media/bicycle.jpg)](media/bicycle.mp4)

[Watch the video](media/bicycle.mp4).

## How it rides

Nothing is trained, so there is no GPU run to wait for. A short program does what a cyclist does, 50 times a second:

- **Pedalling.** The feet are strapped to the pedals, so the leg joints show where the cranks are. The program aims both
  feet a little further round the circle. The servos give like springs, so aiming further pushes harder.
- **Balancing.** It steers toward the side the bicycle is falling to, more strongly at low speed.
- **Turning.** It leans into the turn first, then steers to hold it.
- **Keeping its line.** It adds up its gyro to know how far it has turned, and steers back if that is not what was asked. It
  also learns, within a second or two, how crooked its sensor or its load is.
- **Waiting and stopping.** At zero speed it brakes, turns the pedals level and holds them there.

It uses only the gyro, gravity direction, joint angles and joint speeds that every WonderDuck policy gets, its own last
command, and the requested speed and turn. It is exported as an ONNX skill with the same inputs and outputs as Hiwonder's
policies, plus a small memory.

## Getting on and off

The duck can't get on or off by itself: its feet and body are strapped on. A person does that, and the program keeps it safe:

1. **Getting on.** Ask for zero speed. While its feet are not on the pedals, the legs only move slowly to where level
   pedals are (no joint faster than 3 rad/s in 8 simulated tries) and wait there. They end up to 1.4 cm away, so guide each
   foot onto its pedal and strap it. The pedals don't get pushed during this, even if a speed is asked for by mistake,
   unless both feet are already where the pedals would be. Once both feet are on, it turns the pedals level, which rolls
   the bicycle by up to 8 cm on flat ground, so hold it.
2. **Riding off.** It speeds up gently from standing still on its side wheels.
3. **Stopping.** Asked for zero speed, it stops within 16 cm in the simulated trips below and stands still, held by the
   level pedals.
4. **Getting off.** Hold the bicycle, undo the straps and lift the duck off. In 24 of 24 simulated tries it stood up by itself
   when set down on the floor, with the standing policy it comes with. Switch to that policy only once its feet are free.

If it tips over by more than 40 degrees, it stops pushing and steering. If a foot is more than 6 mm from where its pedal can
be, it stops pedalling and steering until the foot is back. A strap that comes loose can stay within that, and then the legs
keep moving, so stop it by hand.

## Results in simulation

100 rides for each row (seeds 600000 to 600099, not used while tuning), 10 seconds long unless noted. Every ride changes the
battery voltage, servo strength, weight, balance, tire grip, bearing friction, delay and sensor errors. "Upright" means it
never leaned more than 35 degrees.

| Ride | Upright | Also measured |
| --- | --- | --- |
| Side wheels at 3 mm, from a standstill, asked for 0.4 m/s | 100 of 100 | 0.42 m/s |
| Side wheels at 6 mm, from a standstill, asked for 0.5 m/s | 100 of 100 | 0.53 m/s, ends 5 degrees off its line (worst 18) |
| The same, turning left and right at 0.3 rad/s | 100 of 100 | ends 5 degrees off (worst 18) |
| The same, shoved sideways at 0.2 m/s every two seconds | 100 of 100 | ends 7 degrees off (worst 38) |
| A figure eight of two circles about 1.3 m across, 18 s | 100 of 100 | ends 22 cm from where it began (worst 68 cm) |
| A slalom, 18 s | 100 of 100 | |
| Wait 2 s, ride, stop and stand for 6 s, shoved at 0.1 m/s every two seconds, side wheels at 3 mm | 100 of 100 | pedals end level in 100, stands still to within 2 cm |
| The same down a 2 degree slope, not shoved | 100 of 100 | pedals end level in 97 |
| No side wheels, rolling start, 0.5 m/s | 100 of 100 | |
| No side wheels, rolling start, 0.4 m/s | 99 of 100 | |
| No side wheels, 0.5 m/s, shoved at 0.1 m/s every two seconds | 91 of 100 | |

Numbers in the last column are medians unless they say worst. Full results: [`eval/results.json`](eval/results.json).

**Correction.** Until December 30, 2026 the simulated wheels had their weight in the wrong place, the rear wheel's 10 cm
from its axle. Results published here before that are wrong and are replaced by these. Some of those rides also got stuck
at the start, which counted as upright. The printed parts are not affected.

## Run it

No GPU is needed.

```bash
uv run python -m mjlab_microduck.wonderduck.bicycle.evaluate --output experiments/bicycle/eval/results.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.bicycle.record bicycle.mp4
uv run python -m mjlab_microduck.wonderduck.bicycle.skill bicycle.onnx
uv run --with pytest pytest -q tests/test_bicycle.py
```

The evaluation takes about 25 minutes on four CPU cores. The first two commands need Linux or macOS.

## First rides on the real robot

This part is a plan. It has not been tried.

1. Build the bicycle and do its [assembly checks](../../hardware/bicycle/README.md#assembly), with the side wheels low.
2. Export the skill and register it with `robot.setSkill`, as
   [`reaction.py --install`](../../src/mjlab_microduck/wonderduck/picked_up/reaction.py) does for its own. Check that the
   robot's software passes speed and turn requests to a running skill, and that it keeps running at zero speed. This has not
   been confirmed.
3. Ask for zero speed, strap the feet to the pedals, and check that it holds the pedals level and still.
4. Hold the bicycle with its wheels in the air and ask for 0.2 m/s. The pedals should turn forward. Tilt it to the left: the
   handlebars should turn left. If either goes the wrong way, stop.
5. Ride on a hard, flat floor with nothing breakable nearby, walk alongside, and keep fingers away from the cranks.
6. Raise the side wheels to 6 mm once it rides without leaning on them.

## Limits

- The simulated duck is held to the pedals and saddle perfectly. Real straps give, which will make pedalling less exact.
- The play between pegs and helmet is a guess of 0.6 degrees each way, and the handlebars don't bend in the simulation.
- It needs speed. Asked for 0.3 m/s or less, it leans on its side wheels much of the time and doesn't turn as asked.
- It doesn't know where it is. It holds a direction, but someone, or a program that watches where it goes, has to steer it
  around things. While riding off it can veer by 20 degrees, sometimes by 60 or more, before it is back on its line.
- In 7 of the 200 trips with the side wheels at 3 mm it turned more than half a circle away from its line and did not come
  back to it. In the ones looked at, it was leaning on a side wheel after a shove. Leave it room.
- It can't get on or off by itself, or start again after lying on its side.
