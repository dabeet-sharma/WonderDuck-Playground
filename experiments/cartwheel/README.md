# Cartwheel

The WonderDuck tips to its right, goes over its head with its feet in the air, and
lands back on its feet: one full turn in about 0.8 seconds. Then it stands up.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the cartwheel at real speed, then five times slower](media/cartwheel.mp4)

## Results

100 random robots per test, seeds 800000 to 800099. A cartwheel counts as landed when
the body went round sideways exactly once and the duck stands still and upright at
the end. Only turning side over side counts, so a forward roll scores nothing.

| | Normal | Weak battery (6.6 V) | Slippery feet (friction 0.4) |
| --- | ---: | ---: | ---: |
| Landed | **100 of 100** | 99 of 100 | 97 of 100 |
| Ended standing | 100 | 100 | 100 |
| Time until a foot is back on the floor | 0.77 s | 0.86 s | 0.79 s |
| Tipped towards its front or back at most | 30° | 30° | 32° |
| Hardest hit on the head or body | 38 N | 36 N | 41 N |
| Moved | 43 cm | 43 cm | 38 cm |

Numbers below the first two rows are the middle result. In the four misses the duck
stayed standing, but twisted out of line on the way round.

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight and starting tilt. The test runs in the
repository's replay simulator, not in the one used for training. All trials are
in [`eval/cartwheel.json`](eval/cartwheel.json).

## What kind of cartwheel it is

The duck has no arms, so its head does what the hands do in a real cartwheel. The
trunk and the hips also touch the floor on the way over. It leans on its head for a
moment after landing, before it stands up. It only goes to its right.

## Why sideways

Forward, backward and sideways rolls were each tried with a short search (about
three minutes each). This was a quick comparison, not proof of what the robot can do:

| Direction | Furthest turn found |
| --- | --- |
| Forward | about 290° of 360° |
| Backward | about 205°, ending upside down |
| Sideways | 360°, ending upright |

There is already a forward roll for this robot, by
[vplanes](../../community/dances/README.md#released-dances).

## On the real robot

Not tried.

- **The head takes a knock**, 38 N in the middle cartwheel and up to 60 N with a normal
  battery and floor. That is about half of the [front flip](../front-flip/README.md),
  but still five to eight times the robot's weight. Start on a soft mat and check the
  head and neck after every try.
- **Set-up.** The policy takes the usual 61 values and gives 14 joint targets. It
  runs for exactly one second with all commands at zero, starting from a settled
  stand, and then Hiwonder's standing policy takes over. It needs its own skill
  entry in the robot's software with a duration of 1.0 second. That has not been
  tested.
- **Space.** Keep a metre free on its right and half a metre elsewhere.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.cartwheel.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.cartwheel.video cartwheel.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
# Optional: look for another motion to start from
uv run python -m mjlab_microduck.wonderduck.cartwheel.search motion.json --minutes 4

uv run python -m mjlab_microduck.wonderduck.cartwheel.train runs/cartwheel --minutes 6
uv run python -m mjlab_microduck.wonderduck.cartwheel.train runs/polish \
  --start runs/cartwheel/model_XXXXX.pt --minutes 16 --follow 0 --partway 0.2 \
  --std 0.18 --entropy 0 --floor-cost 3 --tidiness 1
```

1. The search finds a cartwheel that works on one average robot. The one used is in
   [`motion.json`](../../src/mjlab_microduck/wonderduck/cartwheel/motion.json).
2. The network copies that motion, then learns by trial and error to make it work on
   all robots. Some attempts start part-way round.
3. The second command stops paying for the copying, and charges more for hard knocks
   and for touching the floor after landing.

The released policy took about 21 minutes. For the first half the policy was in charge
for 1.5 seconds instead of one, which left the duck resting on its head before it
stood up. The commands above run the final version, but have not been run from start
to finish, so expect a similar cartwheel, not the same one.
