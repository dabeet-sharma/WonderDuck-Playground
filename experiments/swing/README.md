# Swinging on a swing

The WonderDuck starts hanging still and pumps itself up with its legs and head,
like a child on a playground swing.

**Status:** a simple controller, not a trained policy, already does this in
simulation. A training task for going higher is ready, but has not been trained.
Nothing here has run on a real robot, and the swing has not been built.

[Video of a simulated run from a standstill](media/swing.mp4)

## Results

| 100 random robots, 60 s, seeds 600000 to 600099 | Pumping | Sitting still |
| --- | ---: | ---: |
| Reached 30 degrees | 100 | 0 |
| Median time to 30 degrees | 9.8 s | - |
| Median swing each way, last 4 s | 47.6 degrees | 0.02 degrees |
| Lowest and highest | 44.6 and 50.4 degrees | 0 and 0.1 degrees |
| Clean runs (within 5 cm of straight, turned less than 15 degrees) | 100 | 100 |
| Furthest sideways | 23 mm | 0.1 mm |

Each robot differs in battery voltage, servo strength, weight, delay, gyro error
and swing friction. The full numbers are in [`eval/pumping.json`](eval/pumping.json).

The controller eases off by itself near this height. Set to go further, it
reached about 54 degrees, but 5 of 64 robots then drifted sideways (seeds 200 to
263, also used for choosing the limit).

## How it works

- **Timing from the gyroscope.** The pitch rate and its leaky sum tell the
  controller where it is in the swing. It has no clock and needs no camera.
- **One pose for each moment of the swing.** Hips, knees, ankles, neck and head
  follow a smooth cycle. A search in simulation chose the cycle.
- **Staying straight.** The head and hips also react to turning and tipping.

The code is in
[`wonderduck/swing/`](../../src/mjlab_microduck/wonderduck/swing).

## The swing

- The crossbar is 75 cm up, with 42 cm cords. Two cords on each side run from one
  point on the bar to the front and back of the seat. With one cord on each
  side, the duck rocked head over heels under its seat.
- The seat is a light frame strapped around the rear of the body, about 80 g if
  printed in PETG. Microduck Playground's seat cuts about 5 mm into the
  WonderDuck's battery, so this one is new.
- In simulation the seat is fixed to the body, and the legs and head can hit it.
  How well a strap holds is untested.

Only the simple shapes of the seat exist so far. A printable version still has
to be drawn, and checked on the real robot. The energy lost in the cords is also
a guess; more loss means a smaller swing.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.swing.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.swing.video swing.mp4

# Search for a better movement. This overwrites pump.json.
uv run --with cma python -m mjlab_microduck.wonderduck.swing.tune
```

All three run on a CPU. The search takes many minutes. The saved movement came
from several searches in a row, so one search will not reproduce it exactly.

## Train a policy

The policy sees only the robot's own sensors, and is paid for height and for new
best angles on both sides while the swing stays straight. To be worth using, it
has to beat the controller above.

```bash
# Short check on a CPU
uv run train Mjlab-Swing-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full training on an NVIDIA GPU
uv run train Mjlab-Swing-Wonderduck --env.scene.num-envs 4096
```

Checkpoints go to `logs/rsl_rl/wonderduck_swing/`, each with an ONNX export.
Test one on the same simulated robots as the controller:

```bash
uv run python -m mjlab_microduck.wonderduck.swing.evaluate --policy PATH/policy.onnx
```

## Before trying it on the robot

- The controller still has to be connected to the robot's software.
- Keep hands and cables out of the arc, use a frame that cannot tip, and add a
  safety tether. The strap must not be the only thing holding the duck.
- Start with a small limit, for example `Pump(amplitude=0.3)`.

## Credit

The idea, the tension-only cords and the training goals come from the swing
experiment in
[Microduck Playground](https://github.com/Vottivott/microduck-playground) by
Hannes von Essen / Vottivott (Apache-2.0). The seat, the four-cord swing, the
controller and the evaluation are specific to this repository.
