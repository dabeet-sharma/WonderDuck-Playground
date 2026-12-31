# Long jump

The WonderDuck takes a running start, places its last steps, leaps over a gap in the
floor with its legs split, and comes to a stop on the far side. A normal leap is about
23 cm, twice the height of its hips.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the whole jump from standing to standing, then the leap five times slower](media/long-jump.mp4)

## Results

100 random robots per test, seeds 900000 to 900099, over a trench 8 cm deep between two
platforms. Each trial is the whole sequence: Hiwonder's standing policy holds the duck
for a second, the duck runs, leaps and stops, and the standing policy takes it back. A
jump counts as cleared when the duck stands still and upright on the far side at the
end and never reached down into the trench.

| Gap | Normal | Weak battery (6.6 V) | Slippery feet (friction 0.4) |
| --- | ---: | ---: | ---: |
| 10 cm | 94 of 100 | 81 of 100 | 87 of 100 |
| 12 cm | 98 of 100 | 84 of 100 | 81 of 100 |
| 14 cm | **95 of 100** | 79 of 100 | 85 of 100 |
| 16 cm | 95 of 100 | 70 of 100 | 82 of 100 |
| 18 cm | 95 of 100 | 63 of 100 | 73 of 100 |

At 14 cm, the middle cleared jump went like this:

| | |
| --- | --- |
| Length, from the last touch before the gap to the first one after it | 22.9 cm |
| Longest time with both feet in the air | 0.09 s |
| Top speed over the gap | 1.32 m/s |
| Hardest push on the feet | 46 N, about six times the robot's weight |

The [running policy](../running/README.md) alone, which does not know about gaps, got
across the 14 cm gap in 4 of 100 tries.

This is the second version of the policy. The first one, from December 28, fell on
about half of its tries on the slippery floor. On the same test it cleared 99, 99, 95,
93 and 88 of 100 on the normal floor from the narrowest gap to the widest, 88, 83,
77, 59 and 42 with the weak battery, and 67, 55, 60, 51 and 36 on the slippery floor.

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight, starting tilt and length of run-up (1.3 to 1.7 m).
The duck is told where the gap is, with an error of up to 1.5 cm. How much that error
matters was tested on 60 more robots at 14 cm, seeds 3000 to 3059: told exactly, 60
cleared it; told 2 cm too near or too far, 56 and 59; told 4 cm too near or too far,
47 and 56. So whatever finds the gap has to be right to about 2 cm. The test runs in the
repository's replay simulator, not in the one used for training. All trials are in
[`eval/`](eval).

## How it works

1. Hiwonder's standing policy holds the duck. Then the running policy brings it up to
   speed.
2. 80 cm before the middle of the gap, the jump policy takes over for 1.44 seconds. It
   is told the distance to the gap, its width, and a rhythm that says where its feet
   should fall, so that the last step before the leap lands in the right place.
3. The running policy takes back and stops the duck, and after 1.5 seconds the
   standing policy holds it again.

The jump policy tends to leap late, so the test tells it that the gap is 3 cm nearer
than it is.

## On the real robot

Not tried.

- **It can't see the gap.** The policy has to be told the distance and the width.
  The distance has to be right to about 2 cm.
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
uv run python -m mjlab_microduck.wonderduck.longjump.train runs/hard \
  --start runs/polish/model_XXXXX.pt --minutes 60 --std 0.1 --follow 0 --fall-cost 3 \
  --widest 0.14 --robots 1536 --rate 5e-5 --hard 0.25
```

1. The search finds changes to the running motion that make one average robot leap. The
   ones used are in [`leap.json`](../../src/mjlab_microduck/wonderduck/longjump/leap.json).
2. The network copies that leap, then learns by trial and error to make it work on all
   robots.
3. In the second command it takes over earlier and is paid for placing its last step.
   This made the biggest difference: before it, the leap was long enough, but often began
   a few centimetres too early or too late.
4. The third command polishes it on wider gaps.
5. The fourth gives a quarter of the robots a weak battery (6.4 to 6.9 V) and a quarter
   slippery feet (grip 0.35 to 0.55). The first version had met neither, and fell on
   about half of its tries on a slippery floor.

The released policy took about 190 minutes. The rewards were still being adjusted
during the first 25, and the commands above have not been run from start to finish, so
expect a similar jump, not the same one.
