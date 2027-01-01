# Moonwalk

The WonderDuck glides backward while its legs seem to walk forward. One foot stands
on its toes and pushes. The other lies flat and slides back along the floor. Then
they swap.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the moonwalk, then slowed down](media/moonwalk.mp4)

## Results

100 random robots per test, seeds 900000 to 900099, 10 seconds each. The normal walk
is Hiwonder's `walking.onnx`, asked to go backward at the same speed.

| | Moonwalk | Normal walk, backward |
| --- | ---: | ---: |
| Share of the way back that the feet slide | **73%** | 9% |
| Heel of the pushing foot rises to | 37° | 4° |
| Time with both feet on the floor | 92% | 16% |
| Highest a foot gets off the floor | 5 mm | 19 mm |
| Speed | 0.108 m/s | 0.148 m/s |
| Motor power | 3.0 W | 0.7 W |

"Highest" is the height that a foot stays under 95% of the time. A foot counts as on
the floor when its lowest end is less than 3 mm up. All values are the middle result.

| Test | Stayed up | Counted as a moonwalk |
| --- | ---: | ---: |
| Straight back | 100 of 100 | 100 of 100 |
| Then stopping | 100 of 100 | 100 of 100 |
| Weak battery, 6.6 V | 100 of 100 | 100 of 100 |
| Turning at 0.4 rad/s | 100 of 100 | 100 of 100 |
| Shoved three times at 0.15 m/s | 98 of 100 | 98 of 100 |
| Slippery floor, grip 0.4 | 100 of 100 | 100 of 100 |
| Whole routine: standing policy, moonwalk, stop, standing policy | 100 of 100 | 100 of 100 |

It counts as a moonwalk if the duck stays up, goes back at 5 cm/s or more, slides for
more than half of the way, and raises its heels by 25° or more.

**Starting and finishing.** In the whole routine, Hiwonder's standing policy holds the
duck for a second, the moonwalk policy takes over and goes back for five seconds, stops
for a second and a half, and the standing policy takes it back. All 100 ducks ended
standing still and upright. The robot's limp-when-falling reflex, checked by the same
rule as in Hiwonder's software, stayed quiet in all of them. In the other tests it
tripped only in the two falls.

What is not perfect yet:

- **A small hop at each swap.** The flat foot slides for about 70% of its way and then
  flicks back the rest, a few millimetres off the floor. A perfect moonwalk would
  slide all the way.
- **It turns at 71% of the rate it is asked for.** That is enough to keep a straight
  line, which the test does with a steering command.
- **Shoves.** Two of 100 ducks fell when shoved. It is less steady than the walk.

This is the second policy. The first one slid for 62% of the way, fell in 10 of 100
shoved runs, turned at 46% of the asked rate, and slid for more than half of the way
on the slippery floor in only 55 of 100 runs. It went a little faster (0.114 m/s) and
raised its heels higher (41°).

Each robot has its own battery voltage, motor delay, floor grip (0.6 to 1.3), weight
and starting tilt. The test runs in the repository's replay simulator, not in the one
used for training. All trials are in [`eval/`](eval).

## On the real robot

Not tried.

- **The floor matters more than for any other skill here.** The slide depends on the
  soles gripping and slipping at the right moments. Start on a smooth, hard floor.
  Carpet will probably stop the slide.
- **Set-up.** [`policies/moonwalk/policy.onnx`](../../policies/moonwalk/README.md) has
  the same inputs and outputs as the walking policy, so it is made for the walking
  slot. Command 0.13 m/s backward to moonwalk and zero to stop. That is under the
  robot's normal speed limit of 0.3 m/s. It can't walk forward, so switch back to the
  walking policy for that.
- **Space.** It goes back about 1.1 m in ten seconds and does not see what is behind it.
- **Wear.** The toes carry most of the weight on their front edge. Check the soles.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.moonwalk.evaluate --out result.json
uv run python -m mjlab_microduck.wonderduck.moonwalk.evaluate --walking --tests straight
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.moonwalk.video moonwalk.mp4

# Drive it yourself in the browser: hold backward
uv run replay-policy velocity policies/moonwalk/policy.onnx --velocity-limits 0.13 0 0.5
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
M=mjlab_microduck.wonderduck.moonwalk

# 1. A teacher learns to balance on the drawn steps
uv run python -m $M.train runs/first --guided --plain --std 0.2 --rate 3e-4 --minutes 5

# 2. Search for a way to put the weight on the pushing toes (optional, waves.json is included)
uv run python -m $M.search runs/first/model_XXXXX.pt waves.json --minutes 4

# 3. A teacher learns the moonwalk
uv run python -m $M.train runs/teacher --guided --start runs/first/model_XXXXX.pt \
  --std 0.2 --lift-cost 3 --rate 3e-4 --minutes 25

# 4. The real policy copies the teacher, then practises on its own
uv run python -m $M.train runs/moonwalk --teacher runs/teacher/model_XXXXX.pt \
  --std 0.13 --lift-cost 5 --entropy 0 --minutes 20

# 5. More practice with harder shoves and slippery floors
uv run python -m $M.train runs/steady --start runs/moonwalk/model_XXXXX.pt --std 0.12 \
  --lift-cost 6 --push 0.2 --slippery 0.25 --entropy 0 --warmup 15 --minutes 25
```

1. [`motion.py`](../../src/mjlab_microduck/wonderduck/moonwalk/motion.py) draws where
   the feet should be at every moment.
2. Whichever foot carries more weight grips, and the other one slides. Learning alone
   ended in shuffling, standing still, or sliding the wrong foot. The search found the
   sway that puts the weight on the toes.
3. The teacher is told the beat, which makes learning much easier, but the robot has
   no input for it. So the real policy copies the teacher and keeps the beat from its
   own joint angles.

4. In the last step a quarter of the robots stand on a floor with little grip (0.3 to
   0.5), shoves are twice as hard, and lifting a foot costs more. That made the slide
   longer on every floor.

The pay for the slide and for steering was adjusted along the way, and the search was
run a second time with `--further`. The commands above use the final version, but have
not been run from start to finish, so expect a similar moonwalk, not the same one.
