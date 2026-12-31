# Limbo

The WonderDuck walks up to a bar, folds itself up, walks under it, stands up again and
stops. It gets under a bar at 14 cm, less than half its own height of 29.5 cm.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: one duck under three bars, each lower than the last](media/limbo.mp4)

## Results

100 random robots per test, seeds 1000000 to 1000099. The bar is solid, and every part
of the duck can hit it, covers included. A try passes only if nothing ever touches the
bar, the duck stays within 10 cm of the middle while it is under it, and it ends
standing still and upright behind it. Posts 20 cm to each side would then have 2 cm to
spare.

| Bar | Passed |
| --- | ---: |
| 20 cm | 100 of 100 |
| 16 cm | 100 of 100 |
| 14 cm | **100 of 100** |
| 13.5 cm | 61 of 100 |
| 13 cm | 0 of 100 |

| Test, with the bar at 14 cm | Passed | Ended standing |
| --- | ---: | ---: |
| Shoved three times at 0.15 m/s | 98 of 100 | 100 of 100 |
| Weak battery, 6.6 V | 99 of 100 | 100 of 100 |
| Slippery floor, grip 0.4 | 85 of 100 | 100 of 100 |
| Told a distance to the bar that is 5 cm off | 99 of 100 | 100 of 100 |

For comparison, Hiwonder's walking policy (`walking.onnx`) with its head told to go
down passes under 29 cm in 100 of 100 tries, 28 cm in 82 and 27 cm in none.

**Starting and finishing.** Every try is the whole routine. Hiwonder's standing policy
holds the duck for a second, the limbo policy takes it under the bar and stops, and the
standing policy takes it back. The robot's limp-when-falling reflex, checked by the same
rule as in Hiwonder's software, stayed quiet in all tries at 13.5 cm and higher.

What is not perfect yet:

- **It ducks forward.** A person does the limbo leaning back. The duck folds its head
  down in front and bends its knees.
- **14 cm is close to the limit.** The lowest balanced crouch with nothing but the feet
  on the floor is 12.8 cm high, and walking adds some bobbing.
- **It drifts on a slippery floor.** 14 of the 15 that failed there touched nothing but
  were more than 10 cm off to one side, up to 19 cm. On normal floors the furthest was
  8 cm.
- **It can't see the bar.** It has to be told how high the bar is and how far away.

Each robot has its own battery voltage, motor delay, floor grip (0.6 to 1.3), weight and
starting tilt, and is told a distance to the bar that is up to 2 cm wrong. The test runs
in the repository's replay simulator, not in the one used for training. All trials are
in [`eval/`](eval).

## On the real robot

Not tried.

- **Set-up.** [`policies/limbo/policy.onnx`](../../policies/limbo/README.md) has the same
  inputs and outputs as the walking policy, with one addition: input 55, the first body
  command, says how low to stay. It is (0.295 minus the height in metres) times 5, so 0
  is standing tall and 0.795 is 13.6 cm. The robot's software has to be able to set that
  number.
- **Lowering and raising.** `allowed_height` in
  [`evaluate.py`](../../src/mjlab_microduck/wonderduck/limbo/evaluate.py) turns the
  distance to the bar into that number: down before the bar, up again behind it, at
  25 cm/s. Someone or something has to give it the distance, to about 5 cm. An operator
  who lowers the duck by hand before the bar and raises it after does the same job.
- **Start without a bar**, then use something light that falls off when it is touched.
- **Heat.** The motors work about two and a half times as hard as in the walk above
  (1.6 W against 0.65 W). Keep the tries short and check the knees.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.limbo.evaluate --out result.json
uv run python -m mjlab_microduck.wonderduck.limbo.evaluate --walking --tests normal --heights 0.29 0.28 0.27
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.limbo.video limbo.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
M=mjlab_microduck.wonderduck.limbo

# 1. Lower and lower, from Hiwonder's walking policy
uv run python -m $M.train runs/first --minutes 40

# 2. Steadier, with harder shoves and slippery floors
uv run python -m $M.train runs/second --start runs/first/model_XXXXX.pt --std 0.12 \
  --lowest-bar 0.135 --height-pay 2 --push 0.15 --slippery 0.2 --entropy 0 --minutes 25

# 3. More slippery floors
uv run python -m $M.train runs/limbo --start runs/second/model_XXXXX.pt --std 0.1 \
  --lowest-bar 0.128 --height-pay 2 --push 0.15 --slippery 0.3 --entropy 0 --minutes 20
```

1. There is no bar in training. The policy is told how high its highest point may be, and
   pays for every millimetre above that. The height goes down as it learns.
2. [`crouch.py`](../../src/mjlab_microduck/wonderduck/limbo/crouch.py) finds a balanced
   crouch for every height. The crouch is built into the network, which sees and moves
   its joints relative to it. That way Hiwonder's walk carries over to the crouch.
   Without it, the duck stayed up but had come down only about 2 cm after ten minutes.
3. After the second run, 8 of 32 ducks tipped over behind the bar. Stopping while
   standing up had been rare in practice. Before the third run it was made common, and
   weak batteries were added to the slippery floors. With that, none of 128 fell.

The commands use the final version of the task, so the first two runs will not come out
exactly the same.
