# Skateboarding

The WonderDuck rides a small skateboard. It stands sideways with its left foot
in front, balances, and steers by leaning, as a person does.

**Status:** once the board is rolling, balancing and steering work in
simulation. The duck cannot yet get on, push off, brake or step off by itself. The
training for that is ready, and a short practice shows that getting on and off can
be learned, but only while a simulated hand steadies the duck. Nothing
here has run on a real robot. The board has a
[printable design](../../hardware/skateboard/README.md) but has not been built.

[Video of a simulated ride](media/ride.mp4), carving down a 1 degree slope (seed
500000). The slope is simulated by tilting gravity, so the floor looks level.

## Results so far

100 trials of 10 seconds for each row, seeds 500000 to 500099, all simulated:

| Ride | Stayed up all 10 s | Median distance |
| --- | ---: | ---: |
| Pushed off at 0.6 m/s, home pose held stiff | 0 | 0.66 m |
| Pushed off at 0.6 m/s, straight on | 82 | 1.29 m |
| Pushed off at 0.6 m/s, carving | 70 | 1.28 m |
| 1 degree slope, home pose held stiff | 1 | 1.01 m |
| 1 degree slope, straight on | 92 | 5.49 m |
| 1 degree slope, carving | 89 | 5.38 m |

Every trial gets a different robot (mass, friction, supply voltage, command
delay), board (truck stiffness, rolling resistance), sensor error and starting
pose. All slope rides also start at 0.6 m/s.

- On a level floor the board rolls to a stop after a metre or so. The trial goes
  on, and the duck has to keep standing on the parked board. The rider does not
  know that it has stopped and keeps leaning to steer, which is why carving does
  worse there.
- Steering is loose. The requested heading swings 23 degrees to each side every
  6 seconds, and the board typically misses it by 27 degrees on the slope,
  because it reacts late and drifts to one side. It turns the way it is told but
  does not follow a line. The numbers are in [`eval/rider.json`](eval/rider.json).

## The board

[`board.py`](../../src/mjlab_microduck/wonderduck/skateboard/board.py) describes
it with the sizes and weights of the
[printable design](../../hardware/skateboard/README.md).

| | |
| --- | --- |
| Deck | 170 x 62 x 6 mm with grip tape, top 33 mm above the floor |
| Wheels | 22 mm across, 10 mm wide |
| Wheelbase, track | 110 mm, 48 mm |
| Weight | 121 g |

Each axle turns on a pivot tilted by 45 degrees, so leaning the deck steers the
front wheels into the turn and the rear wheels out of it. A stop holds the lean
to about 8 degrees, before the deck can touch a wheel. Without that clearance the
simulated board braked hard and threw the duck off, so a real board needs it too.

Guesses to replace with measurements: rolling resistance (1% of the weight,
varied from 0.4% to 2%) and truck stiffness (0.3 Nm/rad, varied from 0.18 to
0.48). The hardware page has a quick way to check the stiffness with a weight.

## How the rider works

[`rider.py`](../../src/mjlab_microduck/wonderduck/skateboard/rider.py) is plain
feedback, not a neural network. It uses the gyroscope and the direction of
gravity. Ankles and hips push against any forward or backward lean. To turn, it
asks for a small lean of up to 4 degrees: backward for left, forward for right.

## Repeat the measurements

```bash
uv run python -m mjlab_microduck.wonderduck.skateboard.evaluate \
  --out experiments/skateboard/eval/rider.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.skateboard.video ride.mp4
```

## Train a whole session

One policy learns everything: stand beside the board, get on, push off, ride,
brake, step off and stand still on the floor.

```bash
# Short check on a CPU
uv run train Mjlab-Skateboard-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full training on an NVIDIA GPU, then the tests that pick a checkpoint
bash experiments/skateboard/train_and_test.sh skateboard-results
```

- **The clock:** the robot cannot measure where the board is. It starts 85 mm
  behind the middle of the board, give or take 10 mm, and then goes by the
  seconds since "get on" and "get off". [`session.py`](../../src/mjlab_microduck/wonderduck/skateboard/session.py)
  turns these, the speed (0.15 to 0.4 m/s, to either side) and the turn rate
  into the policy's inputs.
- **What the policy sees:** the same 61 values as the walking policy, with the
  clock in the unused head and body commands. It never sees the board.
- **Starting point:** `start.npz`, the stair policy after about an hour of
  practice on a processor with `skateboard/train.py`. The deck is lower than the
  stairs that policy climbs.
- **Helping hand:** at first a simulated hand keeps the duck upright and the board
  still and level while the duck gets on or off. It fades out once most sessions
  go well, and there is none during the ride.
- **Starts:** beside the board, halfway onto it (`getting_on.npz`), riding, and
  just before stepping off.

Watch `Metrics/twist/help`, which has to reach 0, and `got_on` and `whole`, the
shares of sessions that get on and that end well. If `Episode_Reward/push` stays
flat, the duck is standing still on the board.

### Tests

[`sessions.py`](../../src/mjlab_microduck/wonderduck/skateboard/sessions.py) runs
whole sessions in a second simulator, without the hand: ordinary ones, with a weak
battery, on a slippery floor, with shoves, and at top speed. Only a session without
a fall that ends standing still on the floor counts as safe.

The starting point is not usable by itself:

| 60 or 120 ordinary sessions | Safe |
| --- | ---: |
| Without the helping hand, seeds 600000 to 600059 | 0 of 60 |
| With the hand at full strength, seeds 605000 to 605119 | 37 of 120 |

It hardly pushes yet: the board stays almost still during the ride.

## Before trying it on the robot

- Start with a person walking beside it, a soft floor and no slope.
- The rider has not been connected to the robot's software yet.
- It cannot get on, brake or step off yet. A person has to do that.
