# Balance beam

The WonderDuck walks along a beam about as wide as one of its feet, stops near the end
and stands still. Its normal walk needs a beam more than three times as wide.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: a 50 mm beam, from the side and from ahead](media/balance-beam.mp4)

## Results

The beam is 1.6 m long and 40 mm high. One foot is 47 mm wide, and in a normal stand the
feet take up 135 mm. Each trial goes from start to finish: the duck stands still for a
second, walks 1.4 m, stops 12 cm before the end, and stands still for three seconds. It
counts only if nothing ever touched the floor, nothing but its feet touched the beam, and
the duck moved less than 2 cm in the last two seconds.

100 random robots per test, seeds 960000 to 960099:

| Test | 60 mm beam | 50 mm beam | 45 mm beam |
| --- | ---: | ---: | ---: |
| Walk | **100** | **99** | **98** |
| Shoved three times at 0.1 m/s | 100 | 98 | 83 |
| Weak battery, 6.6 V | 100 | 99 | 90 |
| Beam position arrives 0.1 s late | 100 | 86 | 52 |
| Beam position three times as far off | 94 | 72 | 40 |
| Slippery beam, grip 0.4 | 79 | 37 | 7 |

Starting and finishing, on the same robots:

| Test | 60 mm beam | 50 mm beam | 45 mm beam |
| --- | ---: | ---: | ---: |
| Placed by hand: lowered onto the beam in its normal stance | 97 | 86 | 75 |
| Sloppy start: up to 1 cm off the middle and turned up to 6° | 100 | 100 | 94 |
| Stops for two seconds halfway, then goes on | 100 | 98 | 89 |
| Stands for 15 seconds at the end | 100 | 95 | 85 |

Hiwonder's walking policy, told the same things:

| | 160 mm beam | 140 mm beam | 120 mm beam |
| --- | ---: | ---: | ---: |
| Stayed on | 93 | 7 | 0 |
| Also stopped and stood still | 13 | 0 | 0 |

The second row is low even on the widest beam because the walking policy keeps stepping
to follow the steering when it is asked to stop.

It walks at 0.16 m/s, sways up to about 1 cm to each side of the middle, and moves 3 to
4 mm after it has stopped. Asked for 0.1 m/s it does 0.13, and asked for 0.2 it does 0.19.

### A repeat on other robots

All of this was repeated on seeds 970000 to 970099, which were not used for training,
for choosing the policy or for the tables above
([`eval/repeat.json`](eval/repeat.json)):

| Test | 60 mm beam | 50 mm beam |
| --- | ---: | ---: |
| Walk | 100 | 100 |
| Shoved | 100 | 99 |
| Weak battery | 100 | 99 |
| Beam position late | 98 | 92 |
| Beam position far off | 96 | 72 |
| Slippery beam | 73 | 39 |
| Placed by hand | 95 | 88 |
| Sloppy start | 100 | 98 |
| Stop halfway | 100 | 98 |
| Stands for 15 seconds | 100 | 98 |
| Walk, contacts twice as stiff | 99 | 97 |
| Placed by hand, contacts twice as stiff | 98 | 91 |
| Walk, asked for 0.1 m/s | 100 | 100 |
| Walk, asked for 0.2 m/s | 100 | 95 |

The simulator's contacts are a little springy. Twice as stiff is the stiffest it takes,
and the walk does not depend on the springiness.

What is not perfect yet:

- **Slippery beams.** This is the weakest point. The duck has no joint that rolls its
  foot sideways, so on a narrow beam it stands on the edges of its feet and needs grip.
- **Being put down.** Lowered onto the beam in its normal stance, it steps its feet
  together by itself, but 3 to 5 in 100 fall off a 60 mm beam while doing that, and more
  on narrower ones.
- **The motors work about twice as hard as in a normal walk.** Joints peak at 14 rad/s
  and 65% of the motors' strongest push, against 7 rad/s and 38% for Hiwonder's walk. They
  use about 2.6 W, against 0.7 W. A real motor may not keep up as well as the simulated one.
- **It leans its head forward** the whole way. Nothing asks for that.

Each robot has its own battery voltage, motor delay, grip (0.6 to 1.3), weight and
starting tilt. The test runs in the repository's replay simulator, not in the one used
for training. All trials are in [`eval/`](eval).

## How it knows where the beam is

A duck can't feel the middle of a beam. A small program has to tell it how far it is off
the middle and how far it is turned away. `steering` in
[`task.py`](../../src/mjlab_microduck/wonderduck/beam/task.py) turns those two numbers
into the sideways and turning commands of the walking policy. The same program asks for
0.15 m/s to walk and for zero to stop.

In the test the position is up to 7 mm off and the direction up to 3°. The first good
policy fell almost every time when they came 0.1 s late, as they might from a camera
(2 of 100 on a 60 mm beam), so the released one was trained with late and rough numbers.

## On the real robot

Not tried.

- **Something has to measure the beam**, such as the duck's camera or one above the beam.
  That program is not written yet. From the table: about 1 cm accurate and no more than
  0.1 s late is enough on 60 mm.
- **A person puts the duck on the beam and lifts it off.** Start the policy with zero
  speed while you still hold the duck just above the beam, then lower it. It brings its
  feet together and stands still until it is asked to walk. Keep a hand close: this is
  where it falls most often. Hiwonder's standing policy keeps the feet too far apart to
  stand on a narrow beam, so lift the duck off before switching back to it.
- **Motors.** See the motor load above. Start with short walks and feel whether the leg
  motors get hot.
- **Set-up.** [`policies/balance-beam/policy.onnx`](../../policies/balance-beam/README.md)
  has the same inputs and outputs as the walking policy, so it is made for the walking slot.
- **Start wide and low.** Try a line on the floor first, then a 100 mm plank, then a
  60 mm one, with a hand near the duck. Rough wood grips better than paint.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.beam.evaluate --out result.json
uv run python -m mjlab_microduck.wonderduck.beam.evaluate --walking --widths .16 .14 .12 --tests walk
uv run python -m mjlab_microduck.wonderduck.beam.evaluate --seed 970000 --contact-time 0.01 --tests walk
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.beam.video balance-beam.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
M=mjlab_microduck.wonderduck.beam.train

# 1. Start from Hiwonder's walk on a wide beam that gets narrower
uv run python -m $M runs/first --minutes 40

# 2. Smaller experiments, narrower beams
uv run python -m $M runs/narrow --start runs/first/model_XXXXX.pt --width .064 \
  --std .12 --warmup 5 --stride 1.5 --entropy 0 --minutes 50

# 3. On to 50 mm
uv run python -m $M runs/narrower --start runs/narrow/model_XXXXX.pt --width .058 \
  --narrowest .048 --pass-mark .8 --std .1 --warmup 5 --stride 1.5 --entropy 0 --minutes 60

# 4. The same again from a wider beam
uv run python -m $M runs/last --start runs/narrower/model_XXXXX.pt --width .07 \
  --narrowest .048 --pass-mark .8 --std .12 --warmup 5 --stride 1.5 --entropy 0 --minutes 75
```

1. The beam starts 160 mm wide and gets narrower while enough ducks stay on it.
2. Training got stuck at 69 mm until the random experiments were made smaller.
3. Paying it to set its feet close together made it fall more. It walks best with its
   feet about 3 cm to each side of the middle.

Slippery beams were added to the training in step 3, and late and rough beam positions in
step 4. The commands above use the final version of the code, which has both from the
start, and have not been run from start to finish. Expect a similar walk, not the same one.
