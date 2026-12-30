# Roller skating and racing

The WonderDuck stands on clip-on inline skates, pushes itself along without lifting its feet, steers, and races up to
three other ducks around an oval.

**Status:** works in simulation only. The skates have not been designed for printing or built, and nothing here has run on a real
robot. Skating is a [trained policy](../../policies/skating/README.md) since December 30, 2026. It learned from the written
program that skated before, and is faster and falls less. The racing, which decides where to go, is still a written
program.

[Video of one race](media/race.mp4) (trained policy, seed 5037, real speed): four ducks, two laps, four overtakes and no
contact. It was picked because it is a lively race; most have fewer overtakes.

## Results

| Test | Trained policy | Written program | Seeds |
| --- | ---: | ---: | --- |
| Skate straight for 8.6 s, then stop, without falling | 100/100 | 99/100 | 5000–5099 |
| Skate for 10.6 s with a left and a right turn, without falling | 100/100 | 100/100 | 5000–5099 |
| Speed at full push, median | 0.97 m/s | 0.66 m/s | 5000–5099 |
| **Ducks that finish a four-duck race of two laps** | **160/160** (98–100%) | 148/160 (87–96%) | 5000–5039 |
| The same when no duck looks at the others | 160/160 | 127/160 | 5000–5039 |

The ranges in brackets are 95% intervals. The seeds were not used to choose any setting or which checkpoint to release.
Every run is listed in [`eval/`](eval/); the trained policy's files start with `policy_`.

- **Skating:** eight in ten runs of the trained policy are between 0.93 and 1.03 m/s. The written program spreads from
  0.45 to 0.86 m/s, depending on how well its wheels roll. At full turn the policy turns by 1.3 rad/s to
  the left and 1.4 to the right.
- **Racing:** the winner's median time is 25.8 s for 22 m, against 28.3 s before. No duck fell or left the track in 40
  races; with the written program 8 fell, 2 left the track and 2 ran out of time. **The ducks touch more often now**, 2.1
  times per race instead of 1.4, and overtake 2.0 times instead of 2.3: probably because they are all close to the same speed
  now and stay in a pack. When they ignore each other they touch 7.3 times.
- **Overtaking:** a duck at full effort starts last, behind three that are asked for 55% of the speed. With the trained
  policy it is in front of all 120 of them after two laps and wins 40 of 40 races (seeds 6000–6039), with 0.5 touches
  per race. With the written program it got past 87 of 120 and won 19 races, because some held-back ducks were still
  fast.
- **Stopping:** told to stop from full speed, also out of a turn, the trained policy stayed up in 120 of 120 tries
  (seeds 3000–3119). Two earlier checkpoints of the same training fell in 14 and 25 of 60 straight runs when told to stop
  at the end, so this was checked before the release.

Every run has other random conditions, separately for each duck: wheel friction, floor grip (0.6 to 1.1), battery
(7.0 to 8.2 V), command delay (15 to 30 ms), weight, and errors in the tilt sensor. **The ranges are guesses.** The floor
is hard, flat and smooth; carpet will not work. These tests run in a second simulator with the measured servo model,
not in the one the policy was trained in.

Repeat them (each test takes one to three minutes on four CPU cores, and the video about 15). Leave out `--policy` for
the written program:

```bash
P=policies/skating/policy.onnx
uv run python -m mjlab_microduck.wonderduck.skating.evaluate skate --attempts 100 --first-seed 5000 --policy $P
uv run python -m mjlab_microduck.wonderduck.skating.evaluate race --races 40 --first-seed 5000 --policy $P
uv run python -m mjlab_microduck.wonderduck.skating.evaluate race --races 40 --first-seed 5000 --policy $P --unaware
uv run python -m mjlab_microduck.wonderduck.skating.evaluate pass --races 40 --first-seed 6000 --policy $P
uv run python -m mjlab_microduck.wonderduck.skating.evaluate pass --races 40 --first-seed 6000 --policy $P --unaware
uv run python -m mjlab_microduck.wonderduck.skating.video race.mp4 --seed 5037 --policy $P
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

The numbers behind the written stroke were found by trial and error in simulation ([`tune.py`](../../src/mjlab_microduck/wonderduck/skating/tune.py)), first for one duck, then with four racing.

The trained policy makes the same kind of stroke. It is given a forward speed up to 0.9 m/s and a turn rate up to
1.2 rad/s, and has the inputs and outputs of the walking policy
([`policy.py`](../../src/mjlab_microduck/wonderduck/skating/policy.py)).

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

## Train

Training has three steps. From scratch, a policy would have to find the stroke by chance, so it starts by copying the
written program.

```bash
# 1. Copy the written program, then practise. About 20 minutes on four CPU cores, no graphics card.
uv run python -m mjlab_microduck.wonderduck.skating.train runs/skating --minutes 20
uv run python scripts/prepare_skating_start.py runs/skating/model_00100.pt start.npz --pack

# 2. Turn that into a starting point for the GPU. experiments/skating/start.npz is the one that was used.
uv run python scripts/prepare_skating_start.py experiments/skating/start.npz start.pt

# 3. Train on an NVIDIA GPU: 4,000 updates took 3 hours on an RTX 3080 Ti.
MICRODUCK_WARM_START=1 uv run train Mjlab-Skating-Flat-Wonderduck --init-checkpoint start.pt \
  --env.scene.num-envs 4096 --agent.max-iterations 4000

# Compare checkpoints in the training simulator, then pick with the tests above.
uv run python scripts/eval_skating.py logs/rsl_rl/wonderduck_skating/*/model_*.pt --out results.json
```

For a short check on a CPU, add `--env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None` to step 3.

- For the first 40 updates only the part that judges the policy learns. Without that, its first random advice ruins a
  policy that can already skate.
- After step 1 the policy skated at about 0.6 m/s. After step 3 it does 0.97 m/s.
- Pick the checkpoint with the tests above, not with the training simulator alone. There, the checkpoints from
  update 1,500 on looked alike, but in the second simulator only the last one stopped safely from full speed.

## Before trying it on a robot

- The skates have to be designed, printed and fitted with bearings.
- The hips must be checked by hand. The robot's simple collision shapes stop a leg at 4 degrees of spread; the exact
  shapes of the parts leave room for about 19 degrees, and the stroke uses that room.
- First tries need a soft surround and a hand ready to catch the duck, because it has no brakes.
