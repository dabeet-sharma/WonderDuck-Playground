# Swinging on a swing

The WonderDuck starts hanging still and pumps itself up with its legs and head,
like a child on a playground swing.

**Status:** works in simulation, with the [printable swing](../../hardware/swing/README.md)
and the program for the robot. Nothing has been built or run on a real robot yet.
The controller is a simple program, not a trained policy. A training task for
going higher is ready, but has not been trained.

[Video of a whole simulated ride](media/swing.mp4): it starts from a standstill,
pumps, brakes and holds still. A hand, which the video does not show, then lifts
it off and stands it on the floor, where it balances by itself again.

## Results

| 100 random robots, 60 s, seeds 730000 to 730099 | Pumping | Sitting still |
| --- | ---: | ---: |
| Reached 30 degrees | 100 | 0 |
| Median time to 30 degrees | 10.0 s | - |
| Median swing each way, last 4 s | 48.4 degrees | 0.3 degrees |
| Lowest and highest | 46.3 and 50.4 degrees | 0.1 and 0.6 degrees |
| Clean runs (within 5 cm of straight, turned less than 15 degrees) | 100 | 100 |
| Furthest sideways | 7 mm | 0.1 mm |

Each robot differs in battery voltage, servo strength, weight, delay, gyro error
and swing friction. The full numbers are in [`eval/pumping.json`](eval/pumping.json).

A second test rehearses whole rides with the files that go on the robot. Small
stand-ins play the robot's own software and the person who lifts the duck off.
Each ride starts with limp legs in a random pose, and the person sets the duck
down up to 6 degrees crooked.

| 100 random robots, seeds 720000 to 720099 | Whole ride, 30 s of pumping | Stopped early at a random moment |
| --- | ---: | ---: |
| Ended standing on the floor | 100 | 100 |
| Stood up while still in the seat, when Enter was pressed too early | 0 | 0 |
| Median time from braking to legs down | 16.4 s | 15.7 s |
| Longest | 27.1 s | 27.1 s |
| Most swing left when the legs went down | 3.1 degrees | 3.2 degrees |

The numbers are in [`eval/ride.json`](eval/ride.json).

A third test changes one thing about the swing or the robot by more than a
careful build would, on 20 robots each (seeds 740000 to 740019). It pumps for
40 s, then brakes.

| Change | Median swing each way | Lowest | Median time to legs down | Most swing left |
| --- | ---: | ---: | ---: | ---: |
| As planned | 48.9 degrees | 47.4 | 15.6 s | 3.3 degrees |
| Cords 34 cm instead of 42 | 48.8 | 47.7 | 11.4 s | 2.8 |
| Cords 52 cm | 50.1 | 48.2 | 23.1 s | 2.9 |
| Three times the losses in cords and air | 44.5 | 43.1 | 11.0 s | 1.8 |
| Six times the losses | 32.8 | 28.9 | 9.0 s | 1.7 |
| Seat half again as heavy | 48.4 | 46.9 | 16.5 s | 3.3 |
| Duck 15% heavier | 48.8 | 47.4 | 22.0 s | 3.3 |
| Servos 40% softer | 46.4 | 40.7 | 21.3 s | 5.6 |
| Servos twice as slow to answer | 49.1 | 47.6 | 18.1 s | 2.4 |
| Gyro reads 0.1 rad/s off | 49.0 | 47.5 | 15.5 s | 2.6 |
| Battery at 6.6 V | 48.2 | 47.1 | 15.5 s | 2.7 |

All 220 runs stayed straight and got their legs down. The numbers are in
[`eval/variations.json`](eval/variations.json).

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
- **Finding the gyroscope's own error.** A swing goes back and forth, so its
  turning rates average zero. The controller subtracts their slow average.

The code is in
[`wonderduck/swing/`](../../src/mjlab_microduck/wonderduck/swing).

## Getting on and off

The duck can't get on or off by itself: the seat hangs above its reach, and it
has no hands for the strap. A person does that, and the robot program makes it
safe.

- **Before the ride** the servos turn on slowly. The program waits until the duck
  hangs upright and still with no weight on its legs, then counts down 5 s. If
  the duck is touched, the countdown starts over.
- **After the ride** it brakes, lets its legs down over 1.5 s and holds that pose.
  It then ignores its gyroscope, so moving the seat doesn't make it kick.
- **Back on the floor** you press Enter, and it stands by itself. It checks first
  that it is upright and still and that its hips and knees give way under its
  weight. In the seat they don't, so pressing Enter too early does nothing.
- **Stopping early.** Ctrl-C brakes in the same way at any moment. A second
  Ctrl-C switches the servos off at once. The program also brakes if the seat
  twists wildly, and goes limp if the duck stays tipped over.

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
uv run python -m mjlab_microduck.wonderduck.swing.variations --out variations.json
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
   `python3 ride.py`. The legs and head pump, then go down and hold still. Check
   that nothing jams. Press Enter while it still hangs in your hands: it must
   refuse to stand up. Then stand it on the floor and press Enter again.
4. Strap the duck into the seat while it is switched off or limp, run
   `python3 ride.py` and step back. If it swings straight, install it again with
   more seconds, then with `--amplitude 0.5`, and last with the full 0.85.
5. When the program says that the duck is holding still, steady the seat, undo the
   strap, stand the duck on the floor with a light hold and press Enter.

Good to know:

- The robot's own software times the pumping, brakes and holds still, even if
  `ride.py` dies or the connection drops. To take the duck off after that, run
  `python3 ride.py --finish`.
- The weight check is tuned in simulation only. If it refuses although the duck
  stands on the floor, type `stand` and press Enter. Never do that in the seat.
- The robot's software does not go limp by itself in a fall while a skill runs.
  `ride.py` does that after 1.5 s. Stay next to it, with a hand near the power
  switch.

## Credit

The idea, the tension-only cords and the training goals come from the swing
experiment in
[Microduck Playground](https://github.com/Vottivott/microduck-playground) by
Hannes von Essen / Vottivott (Apache-2.0). The seat, the four-cord swing, the
controller, the robot program and the evaluation are specific to this repository.
