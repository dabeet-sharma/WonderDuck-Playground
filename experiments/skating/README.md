# Roller skating and racing

The WonderDuck stands on clip-on inline skates, pushes itself along without lifting its feet, steers, and races up to
three other ducks around an oval.

**Status:** works in simulation only. The skates have not been designed for printing or built, and nothing here has run on a real
robot. What skates and races now is a written program. A learned version is ready to train, but not trained yet.

[Video of one race](media/race.mp4) (seed 5011, real speed): four ducks, two laps, seven overtakes and no contact. It was
picked because it is a lively race; most have fewer overtakes.

## Results

| Test | Result | Rate (95% interval) | Seeds |
| --- | ---: | --- | --- |
| Skate straight for 8.6 s without falling | 99/100 | 99% (95–100%) | 5000–5099 |
| Skate for 10.6 s with a left and a right turn, without falling | 100/100 | 100% (96–100%) | 5000–5099 |
| **Ducks that finish a four-duck race of two laps** | **148/160** | 93% (87–96%) | 5000–5039 |
| The same when no duck looks at the others | 127/160 | 79% (73–85%) | 5000–5039 |

The seeds were not used to choose any setting. Every run is listed in [`eval/`](eval/).

- **Skating:** the median speed is 0.66 m/s, and 0.45 to 0.86 m/s covers eight in ten runs. At full turn the duck turns
  by about 1.4 rad/s to either side.
- **Racing:** the winner's median time is 28.3 s for 22 m. Ducks touch 1.4 times per race and overtake 2.3 times. When
  they ignore each other they touch 11 times. Of the 12 ducks that did not finish, 8 fell, 2 left the track and
  2 ran out of time.
- **Overtaking:** a duck at full effort starts last, behind three that push at 55%. After two laps it is in front of 87
  of those 120 ducks and wins 19 of 40 races (seeds 6000–6039). Some of the held-back ducks are still fast, because their
  wheels roll better. Ignoring the others, the quick duck gets past just as many (91 of 120), but the ducks touch
  4.2 times per race instead of 1.2.

Every run has other random conditions, separately for each duck: wheel friction, floor grip (0.6 to 1.1), battery
(7.0 to 8.2 V), command delay (15 to 30 ms), weight, and errors in the tilt sensor. **The ranges are guesses.** The floor
is hard, flat and smooth; carpet will not work.

Repeat them (each test takes one to three minutes on four CPU cores, and the video about 15):

```bash
uv run python -m mjlab_microduck.wonderduck.skating.evaluate skate --attempts 100 --first-seed 5000
uv run python -m mjlab_microduck.wonderduck.skating.evaluate race --races 40 --first-seed 5000
uv run python -m mjlab_microduck.wonderduck.skating.evaluate race --races 40 --first-seed 5000 --unaware
uv run python -m mjlab_microduck.wonderduck.skating.evaluate pass --races 40 --first-seed 6000
uv run python -m mjlab_microduck.wonderduck.skating.evaluate pass --races 40 --first-seed 6000 --unaware
uv run python -m mjlab_microduck.wonderduck.skating.video race.mp4 --seed 5011
```

Without a display, set `MUJOCO_GL=egl`.

## How it skates

- **The skates.** Each foot stands on two free wheels in line, 24 mm across and 76 mm apart, one in front of the foot and
  one behind it. The duck stands 14 mm higher than without them. They have no motor and no brake ([`skates.py`](../../src/mjlab_microduck/wonderduck/skating/skates.py)).
- **The stroke** is a swizzle: the toes point out while the legs spread, and in while they close. Both skates stay on the
  floor, and every sideways push also rolls the duck forward.
- **Turning.** Two wheels in line resist turning, so the duck shifts its weight from foot to foot, and each skate turns
  while it carries less.
- **Balance** uses the robot's tilt sensor and joint angles, 50 times a second.

The numbers behind the stroke were found by trial and error in simulation ([`tune.py`](../../src/mjlab_microduck/wonderduck/skating/tune.py)), first for one duck, then with four racing.

## How it races

Ten times a second each duck compares nine lines across the track ([`racer.py`](../../src/mjlab_microduck/wonderduck/skating/racer.py)):

- the inside is shorter in the turns, but too tight for a fast duck
- a line behind a slower duck costs time, so it moves over early to pass on either side
- it never moves across a duck beside it, and gives a fallen duck extra room
- when there is no way past, it eases off and waits behind. In a turn it keeps pushing a little, because the skates only
  steer while they push

The duck behind has to avoid contact. A duck retires when it falls or its middle leaves the 1 m wide track.

**Each duck is told where all ducks are**, 0.1 s late and about 1 cm off. On a real track that needs something like a camera above
it, which is not written yet.

## Train the learned version

The task asks for a forward speed up to 0.8 m/s and a turn rate up to 1.2 rad/s, so the race program could steer the
trained policy too. It has only been checked in a short CPU run.

```bash
# Short check on a CPU
uv run train Mjlab-Skating-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full training on an NVIDIA GPU
uv run train Mjlab-Skating-Flat-Wonderduck --env.scene.num-envs 4096
```

## Before trying it on a robot

- The skates have to be designed, printed and fitted with bearings.
- The hips must be checked by hand. The robot's simple collision shapes stop a leg at 4 degrees of spread; the exact
  shapes of the parts leave room for about 19 degrees, and the stroke uses that room.
- First tries need a soft surround and a hand ready to catch the duck, because it has no brakes.
