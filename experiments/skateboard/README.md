# Skateboarding

The WonderDuck rides a small skateboard. It stands sideways with its left foot
in front, balances, and steers by leaning, as a person does.

**Status:** once the board is rolling, balancing and steering work in
simulation. The duck cannot get itself going yet: pushing off the floor needs a
trained policy, and the training task for that is ready but not trained. Nothing
here has run on a real robot. The board has a
[printable design](../../hardware/skateboard/README.md) but has not been built.

[Video of a simulated ride](media/ride.mp4), carving down a 1 degree slope (seed
500000). The slope is simulated by tilting gravity, so the floor looks level.

## Results so far

100 trials of 10 seconds for each row, seeds 500000 to 500099, all simulated:

| Ride | Stayed up all 10 s | Median distance |
| --- | ---: | ---: |
| Pushed off at 0.6 m/s, home pose held stiff | 0 | 0.61 m |
| Pushed off at 0.6 m/s, straight on | 66 | 1.23 m |
| Pushed off at 0.6 m/s, carving | 38 | 1.10 m |
| 1 degree slope, home pose held stiff | 0 | 0.79 m |
| 1 degree slope, straight on | 71 | 4.10 m |
| 1 degree slope, carving | 63 | 4.08 m |

Every trial gets a different robot (mass, friction, supply voltage, command
delay), board (truck stiffness, rolling resistance), sensor error and starting
pose. All slope rides also start at 0.6 m/s.

These numbers replace better ones published until December 30, 2026. The simulated
board had its weight in the wrong places then: the deck's 30 mm too high and each
wheel's 24 mm outside its axle.

- On a level floor the board rolls to a stop after a metre or so. The trial goes
  on, and the duck has to keep standing on the parked board. The rider does not
  know that it has stopped and keeps leaning to steer, which is why carving does
  worse there.
- Steering is loose. The requested heading swings 23 degrees to each side every
  6 seconds, and the board typically misses it by 23 degrees on the slope,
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

## Train a policy that can push off

Not trained yet. The goal: a person puts the duck on the board. It holds still, pushes
off, rides at the speed and turn rate it is asked for (up to 0.4 m/s, to either side),
brakes and holds still again. Then a person lifts it off.

This needs an NVIDIA GPU. Run the short check first.

```bash
# Short check on a CPU
uv run train Mjlab-Skateboard-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full training, then a test of its checkpoints in a second simulator
bash experiments/skateboard/train_and_test.sh skateboard-result
```

- **Starts:** always on the board: at rest, rolling, or in the middle of a push.
  `scripts/prepare_skateboard_starts.py` collected the moments in `pushing.npz` from
  hand-tuned pushes that got the board rolling but ended in a fall.
- **First policy:** `start.npz`, practised on a CPU. One policy practised standing still
  and another riding; a third learned to do both. It pushes off to
  either side, but rides in a low crouch with a foot on the floor and often falls when
  it brakes.
- **No props:** a first run of 1,340 rounds held still with its head and one foot on the
  floor. Now a low head ends the try. Crouching, and a foot on the floor that neither
  pushes nor brakes, cost reward. These costs grow over the first 1,000 rounds: with all
  of them at once, the duck stopped riding. To go on from a checkpoint's skills with new
  rules, set `WONDERDUCK_SKATEBOARD_START` to its `.pt` file.
- **What the policy sees:** the same 61 values as the walking policy, with a beat for
  the pushes in place of the head commands. It never sees the board's speed. Only the
  critic, which helps during training, does.
- **Reward:** the requested speed and turn, staying over the board, feet on their
  places, pushing with the rear foot while too slow, holding still when asked to, and
  small, smooth movements.

Watch `Metrics/twist/speed_share`, the share of the requested speed that the ducks
reach. If it stays near 0, they only stand on the board, and the script ends early.

## Before trying it on the robot

- Start with a person walking beside it, a soft floor and no slope.
- The rider has not been connected to the robot's software yet.
- It cannot get on or off, so a person has to do that. The feedback rider cannot brake.
