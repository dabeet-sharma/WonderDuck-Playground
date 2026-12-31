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
| Landed | **100 of 100** | 100 of 100 | 98 of 100 |
| Ended standing | 100 | 100 | 99 |
| Time until a foot is back on the floor | 0.64 s | 0.67 s | 0.67 s |
| Tipped towards its front or back at most | 26° | 23° | 29° |
| Hardest hit on the head or body | 37 N | 40 N | 40 N |
| Moved | 36 cm | 37 cm | 36 cm |

Numbers below the first two rows are the middle result. Of the two misses, one duck
went round too far and ended standing, and one fell and stayed down.

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight and starting tilt. The test runs in the
repository's replay simulator, not in the one used for training. All trials are
in [`eval/cartwheel.json`](eval/cartwheel.json).

This is the second policy, from December 31, 2026. It was trained further on slippery
floors, weak batteries and a skill that ends a little early or late. Both policies were
compared on 200 other robots per test (seeds 920000 to 920199):

| Landed, of 200 | First policy | This policy |
| --- | ---: | ---: |
| Normal | 200 | 200 |
| Weak battery | 200 | 200 |
| Slippery feet | 185 | 200 |
| Skill ended 0.1 s early | 200 | 200 |
| Skill ended 0.1 s late | 196 | 200 |
| Checked again 10 s after the start | 200 | 200 |

Those trials are in [`eval/cartwheel-seeds-920000.json`](eval/cartwheel-seeds-920000.json)
and [`eval/first-policy-seeds-920000.json`](eval/first-policy-seeds-920000.json).

## Start and finish

The duck starts from its normal stand and ends in it. Same 100 robots as in the first table:

| | Ended standing | Limp reflex stayed quiet |
| --- | ---: | ---: |
| Normal | 100 of 100 | 100 |
| Weak battery | 100 | 100 |
| Slippery feet | 99 | 98 |
| Skill ended 0.1 s early | 100 | 100 |
| Skill ended 0.1 s late | 100 | 100 |
| Checked again 10 s after the start | 100 | 100 |

On the 200 other robots all 1,200 trials ended standing, and the reflex tripped in two
of them.

The limp reflex is the robot's own protection that lets the motors go slack when it
seems to be falling. The robot switches it off while a skill runs and on again
afterwards. Where it tripped, it did so within 0.4 s of the hand-over. On a real robot
the duck would then go limp, which this test does not play out.

## To the left

[`policy-left.onnx`](../../policies/cartwheel/policy-left.onnx) goes to the left. It is
the same policy seen in a mirror, made by
[`mirror.py`](../../src/mjlab_microduck/wonderduck/cartwheel/mirror.py) without any
training. On the same 100 robots it landed 100 normally, 100 with a weak battery and 97
with slippery feet, and ended standing in all 600 trials of the six tests. Those are in
[`eval/cartwheel-left.json`](eval/cartwheel-left.json).

## What kind of cartwheel it is

The duck has no arms, so its head does what the hands do in a real cartwheel. The
trunk and the hips also touch the floor on the way over, and the head is still on the
floor for a moment after the feet come down.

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

- **The head takes a knock**, 37 N in the middle cartwheel and up to 55 N with a normal
  battery and floor (78 N on a slippery one). That is about half of the
  [front flip](../front-flip/README.md), but still five to seven times the robot's weight. Start on a soft mat and check the
  head and neck after every try.
- **Set-up.** The policy takes the usual 61 values and gives 14 joint targets. It
  runs for exactly one second with all commands at zero, starting from a settled
  stand, and then Hiwonder's standing policy takes over. It needs its own skill
  entry in the robot's software with a duration of 1.0 second. That has not been
  tested.
- **Space.** Keep a metre free on the side it goes to and half a metre elsewhere.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.cartwheel.evaluate --out result.json
uv run python -m mjlab_microduck.wonderduck.cartwheel.evaluate --side left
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
uv run python -m mjlab_microduck.wonderduck.cartwheel.train runs/harden \
  --start runs/polish/model_XXXXX.pt --minutes 23 --follow 0 --partway 0.2 \
  --std 0.15 --entropy 0 --floor-cost 5 --tidiness 1 --grip 0.3 1.4 --volts 6.4 8.2 \
  --timing 0.12

# The left-hand policy
uv run python -m mjlab_microduck.wonderduck.cartwheel.mirror policy.onnx policy-left.onnx
```

1. The search finds a cartwheel that works on one average robot. The one used is in
   [`motion.json`](../../src/mjlab_microduck/wonderduck/cartwheel/motion.json).
2. The network copies that motion, then learns by trial and error to make it work on
   all robots. Some attempts start part-way round.
3. The second command stops paying for the copying, and charges more for hard knocks
   and for touching the floor after landing.

4. The third command practises on slippery floors and weak batteries, and with the
   skill ended up to 0.12 s early or late, as a robot with loose timing might.

The first policy took about 21 minutes and the third command another 23 (14 minutes
without `--timing`, then 9 with it). For the first half the policy was in charge
for 1.5 seconds instead of one, which left the duck resting on its head before it
stood up. The commands above run the final version, but have not been run from start
to finish, so expect a similar cartwheel, not the same one.
