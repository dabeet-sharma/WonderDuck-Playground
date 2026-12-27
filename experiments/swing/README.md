# Swinging on a swing

The WonderDuck starts hanging still and pumps itself up with its legs and head,
like a child on a playground swing.

**Status:** works in simulation, with the [printable swing](../../hardware/swing/README.md)
and the program for the robot. Nothing has been built or run on a real robot yet.
The controller is a simple program, not a trained policy. A training task for
going higher is ready, but has not been trained.

[Video of a whole simulated ride](media/swing.mp4): it starts from a standstill,
pumps, and brakes until it is nearly still.

## Results

| 100 random robots, 60 s, seeds 700000 to 700099 | Pumping | Sitting still |
| --- | ---: | ---: |
| Reached 30 degrees | 100 | 0 |
| Median time to 30 degrees | 8.6 s | - |
| Median swing each way, last 4 s | 48.1 degrees | 0.3 degrees |
| Lowest and highest | 45.9 and 50.0 degrees | 0.1 and 0.6 degrees |
| Clean runs (within 5 cm of straight, turned less than 15 degrees) | 100 | 100 |
| Furthest sideways | 9 mm | 0.1 mm |

Each robot differs in battery voltage, servo strength, weight, delay, gyro error
and swing friction. The full numbers are in [`eval/pumping.json`](eval/pumping.json).

A second test rehearses whole rides with the files that go on the robot. A small
stand-in plays the part of the robot's own software. With 30 s of pumping, on
100 more robots (seeds 710000 to 710099):

| Whole ride | |
| --- | ---: |
| Pumped, braked and went limp as planned | 100 of 100 |
| Highest swing, median and lowest | 49.2 and 47.2 degrees |
| Time from the start of braking to going limp, median and longest | 30 and 40 s |
| Swing left when it goes limp, median and largest | 3.0 and 4.8 degrees |

The full numbers are in [`eval/ride.json`](eval/ride.json).

The controller eases off by itself near this height. Set to go further with an
earlier, lighter seat, it reached about 54 degrees, but 5 of 64 robots then
drifted sideways (seeds 200 to 263, also used for choosing the limit).

## How it works

- **Timing from the gyroscope.** The pitch rate and its leaky sum tell the
  controller where it is in the swing. It has no clock and needs no camera.
- **One pose for each moment of the swing.** Hips, knees, ankles, neck and head
  follow a smooth cycle. A search in simulation chose the cycle.
- **Staying straight.** The head and hips also react to turning and tipping.
- **Braking.** The same cycle, turned around, takes the swing's energy out again.

The code is in
[`wonderduck/swing/`](../../src/mjlab_microduck/wonderduck/swing).

## The swing

- The crossbar is 75 cm up, with 42 cm cords. Two cords on each side run from one
  point on the bar to the front and back of the seat. With one cord on each
  side, the duck rocked head over heels under its seat.
- The seat is a printed hoop and back, about 220 g with its screws, strap and
  foam. Microduck Playground's seat cuts about 5 mm into the WonderDuck's battery,
  so this one is new.
- In simulation the seat is fixed to the body, and the legs and head can hit it.
  How well a strap holds is untested.
- The energy lost in the cords is a guess. More loss means a smaller swing.

Print files, parts to buy and assembly are in
[`hardware/swing/`](../../hardware/swing/README.md).

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.swing.evaluate --out result.json
uv run python -m mjlab_microduck.wonderduck.swing.rehearse --out ride.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.swing.video swing.mp4

# Search for a better movement. This overwrites pump.json.
uv run --with cma python -m mjlab_microduck.wonderduck.swing.tune
```

All of these run on a CPU. The search takes many minutes. The saved movement came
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

## On the robot

None of this has been tried on a real robot. Build and test the swing first, as
in [its guide](../../hardware/swing/README.md), with the weights on the floor
rails and the tether tied. Keep hands, faces and cables out of the arc.

1. On your computer, write a skill with a small limit, then copy it and `ride.py`
   to the robot:

   ```bash
   uv run python -m mjlab_microduck.wonderduck.swing.skill swing.onnx --amplitude 0.3
   scp swing.onnx src/mjlab_microduck/wonderduck/swing/ride.py ROBOT:
   ```

2. On the robot, register it with a short pumping time:

   ```bash
   python3 ride.py --install swing.onnx --seconds 5
   ```

3. **First hold the duck in the air by its body, off the swing**, and run
   `python3 ride.py`. The servos move to the standing pose, the legs and head
   pump, then hold still, and the duck goes limp. Check that nothing jams.
   Ctrl-C makes it go limp at once.
4. Strap the duck into the seat and run `python3 ride.py` again. If it swings
   straight, install it again with more seconds, then with `--amplitude 0.5`, and
   last with the full 0.85.

Good to know:

- The robot's own software times the pumping and then brakes and holds still for
  up to ten minutes, even if `ride.py` dies. After that the standing policy takes
  over and would kick about in the seat, so switch the robot off before then.
- The robot's software does not go limp by itself in a fall while a skill runs.
  Stay next to it, with a hand near the power switch.

## Credit

The idea, the tension-only cords and the training goals come from the swing
experiment in
[Microduck Playground](https://github.com/Vottivott/microduck-playground) by
Hannes von Essen / Vottivott (Apache-2.0). The seat, the four-cord swing, the
controller, the robot program and the evaluation are specific to this repository.
