# Front flip

The WonderDuck leans back, throws itself forward, springs off its head and lands
on its feet: one full turn in about 0.7 seconds.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the flip at real speed, then five times slower](media/front-flip.mp4)

## Results

100 random robots per test, seeds 800000 to 800099. A flip counts as landed when
the body went round exactly once and the duck stands still and upright at the end.

| | Normal | Weak battery (6.6 V) | Slippery feet (friction 0.4) |
| --- | ---: | ---: | ---: |
| Landed | **100 of 100** | 99 of 100 | 99 of 100 |
| Ended standing | 100 | 100 | 100 |
| Turned with nothing touching the floor | 311° of 360° | 267° | 319° |
| Longest single flight | 0.19 s | 0.19 s | 0.19 s |
| Head or body on the floor | 0.16 s | 0.32 s | 0.19 s |
| Hardest hit on the head or body | 76 N | 89 N | 76 N |

Numbers below the first two rows are the middle result. In the two misses the duck
stayed standing without going round.

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight and starting tilt. The test runs in the
repository's replay simulator, not in the one used for training. All trials are
in [`eval/front-flip.json`](eval/front-flip.json).

## Start and finish

The duck starts from its normal stand and ends in it. Same 100 robots:

| | Ended standing | Limp reflex stayed quiet |
| --- | ---: | ---: |
| Normal | 100 of 100 | 100 |
| Weak battery | 100 | 99 |
| Slippery feet | 100 | 99 |
| Skill ended 0.1 s early | 100 | 100 |
| Skill ended 0.1 s late | 100 | 99 |
| Checked again 10 s after the start | 100 | 100 |

On 240 other robots (seeds 910000 to 910039 and 911000 to 911199) two rows came out a little lower. With the skill
ended 0.1 s late, 236 of 240 ended standing and the reflex stayed quiet in 226. On slippery feet all 240 ended standing,
with the reflex quiet in 231. All 240 normal flips landed, with the reflex quiet every time.

The limp reflex is the robot's own protection that lets the motors go slack when it
seems to be falling. The robot switches it off while a skill runs and on again
afterwards. In the three trials above where it tripped, it did so within 0.4 s of the
hand-over, while the duck was still settling; on a real robot the duck would then
sag to the floor from a low squat.

## What kind of flip it is

It is a headspring, as in gymnastics, not a flip that clears the floor completely.
The head touches down once on the way round and pushes off again. The landing is a
deep squat: the backs of the legs brush the floor in nearly every flip, and only 2
of 100 landed on the feet alone.

A flip without touching looks out of reach for these motors. A
[search](../../src/mjlab_microduck/wonderduck/flip/search.py) over thousands of
jumps found nothing that turned more than about 210° before touching down. That
is not proof, but it is well short of a full turn.

## On the real robot

Not tried, and riskier than the other skills here.

- **The head takes a hard knock**, 76 N in the middle flip and up to 118 N, about 10
  to 15 times the robot's weight. How well the head shell and neck motors survive
  that is not known. Start on a thick, soft mat, and check them after every flip.
- **Set-up.** The policy takes the usual 61 values and gives 14 joint targets. It
  runs for exactly one second with all commands at zero, starting from a settled
  stand, and then Hiwonder's standing policy takes over. It needs its own skill
  entry in the robot's software with a duration of 1.0 second. That has not been
  tested.
- **Space.** It travels about 35 cm. Keep half a metre free on all sides.
- **Battery.** The motors peak near 48 W for a moment.

For a gentler trick that has already run on a real robot, see the forward roll by
[vplanes](../../community/dances/README.md#released-dances), which stays on the floor.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.flip.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.flip.video flip.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
# Optional: look for another take-off to start from
uv run python -m mjlab_microduck.wonderduck.flip.search takeoff.json --minutes 7

uv run python -m mjlab_microduck.wonderduck.flip.train runs/flip --minutes 60
uv run python -m mjlab_microduck.wonderduck.flip.train runs/polish \
  --start runs/flip/model_XXXXX.pt --minutes 25 --follow 0 --midair 0.2 \
  --std 0.18 --entropy 0 --floor-cost 4
```

1. The search finds a take-off that spins the duck as far as possible. The one used
   is in [`takeoff.json`](../../src/mjlab_microduck/wonderduck/flip/takeoff.json).
   Training from nothing only learned to tip over onto the head.
2. The network first copies that take-off, then learns the rest by trial and error.
   Turning is paid once per radian, and more while nothing touches the floor.
3. Some attempts start in the air, part-way round, to practise the landing.
4. Hiwonder's standing policy is in charge before and after the flip in training
   too, so the flip learns to end in a way that it can hold.

### Tried: a landing on the feet alone

Training on for 35 more minutes with a cost on legs that brush the floor
(`--clean 25 --knock 2`) gave 8 clean landings of 100 instead of 2 and a head knock
about 5% softer. But it landed only 97 of 100 on slippery feet, and the limp reflex
tripped after 4 of 100 normal flips. That is not better overall, so the released
policy is still the one from December 27.

The released policy took about 85 minutes in several rounds, and the rewards, the
starts in the air and the hand-over were still being changed between them. The
commands above run the final version, but have not been run from start to finish,
so expect a similar flip, not the same one.
