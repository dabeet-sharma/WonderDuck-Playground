# Long jump

The WonderDuck takes a running start, places its last steps, leaps over a gap in the
floor with its legs split, and runs on. A normal leap is about 22 cm, twice the
height of its hips.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the jump at real speed, then five times slower](media/long-jump.mp4)

## Results

100 random robots per test, seeds 900000 to 900099, over a trench 8 cm deep between two
platforms. A jump counts as cleared when the duck stands upright on the far side at
the end and never reached down into the trench.

| Gap | Normal | Weak battery (6.6 V) | Slippery feet (friction 0.4) |
| --- | ---: | ---: | ---: |
| 10 cm | **100 of 100** | 89 of 100 | 57 of 100 |
| 12 cm | 98 of 100 | 86 of 100 | 55 of 100 |
| 14 cm | **96 of 100** | 76 of 100 | 52 of 100 |
| 16 cm | 93 of 100 | 68 of 100 | 43 of 100 |
| 18 cm | 85 of 100 | 43 of 100 | 41 of 100 |

At 14 cm, the middle cleared jump went like this:

| | |
| --- | --- |
| Length, from the last touch before the gap to the first one after it | 21.9 cm |
| Longest time with both feet in the air | 0.085 s |
| Top speed over the gap | 1.32 m/s |
| Hardest push on the feet | 47 N, about six times the robot's weight |

The [running policy](../running/README.md) alone, which does not know about gaps, got
across the 14 cm gap in 1 of 100 tries.

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight, starting tilt and length of run-up (1.3 to 1.7 m).
The duck is told where the gap is, with an error of up to 1.5 cm. The test runs in the
repository's replay simulator, not in the one used for training. All trials are in
[`eval/`](eval).

## How it works

1. The running policy brings the duck up to speed.
2. 80 cm before the middle of the gap, the jump policy takes over for 1.44 seconds. It
   is told the distance to the gap, its width, and a rhythm that says where its feet
   should fall, so that the last step before the leap lands in the right place.
3. The running policy takes back and stops the duck.

The jump policy tends to leap late, so the test tells it that the gap is 3 cm nearer
than it is.

## On the real robot

Not tried.

- **It can't see the gap.** The policy has to be told the distance and the width.
  On the robot that needs something new, such as a marker found by the camera. Nothing
  here does that yet.
- **Set-up.** The policy takes the usual 61 values and gives 14 joint targets, but four of
  the inputs meant for head and body commands carry the gap instead. Hiwonder's software
  would need a small change to fill them and to switch policies on time.
- **Start without a gap.** Two strips of tape on a flat floor show the same jump with
  nothing to fall into. Use a grippy floor and a full battery: those matter most.
- **Limits.** The notes on speed limit, heat and space for the
  [run](../running/README.md#on-the-real-robot) apply here too.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.longjump.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.longjump.video jump.mp4 --gap 0.16
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
# Optional: look for another leap to start from
uv run python -m mjlab_microduck.wonderduck.longjump.search leap.json --minutes 6

uv run python -m mjlab_microduck.wonderduck.longjump.train runs/first --late --minutes 25 --std 0.28
uv run python -m mjlab_microduck.wonderduck.longjump.train runs/longjump --earlier \
  --start runs/first/model_XXXXX.pt --minutes 90 --std 0.16 --follow 0 --fall-cost 3 \
  --widest 0.12 --robots 1536
uv run python -m mjlab_microduck.wonderduck.longjump.train runs/polish \
  --start runs/longjump/model_XXXXX.pt --minutes 30 --std 0.1 --follow 0 --fall-cost 3 \
  --widest 0.14 --robots 1536 --rate 5e-5
```

1. The search finds changes to the running motion that make one average robot leap. The
   ones used are in [`leap.json`](../../src/mjlab_microduck/wonderduck/longjump/leap.json).
2. The network copies that leap, then learns by trial and error to make it work on all
   robots.
3. In the second command it takes over earlier and is paid for placing its last step.
   This made the biggest difference: before it, the leap was long enough, but often began
   a few centimetres too early or too late.
4. The third command polishes it on wider gaps.

The released policy took about 145 minutes. The rewards were still being adjusted
during the first 25, and the commands above have not been run from start to finish, so
expect a similar jump, not the same one.
