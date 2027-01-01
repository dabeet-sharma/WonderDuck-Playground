# Skateboarding

The WonderDuck rides a small skateboard. It stands sideways with its left foot
in front, balances, and steers by leaning, as a person does.

**Status:** two ways to ride, both only in simulation. A written program balances and
steers once the board is rolling. A [trained policy](../../policies/skateboard/README.md)
also pushes itself off with its rear foot and gets close to the speed it is asked for. But
when it brakes, it usually drops onto a leg beside the board instead of standing on it, so
**it can't finish a ride safely yet**. It doesn't steer either. The
training was ended early. It is set aside for now, with more training planned for later. The board has a
[printable design](../../hardware/skateboard/README.md) but has not been built.

- [The trained policy](media/push.mp4) pushing off and riding, until a leg hits the
  floor while it brakes, as on about half of its rides (seed 620002).
- [The written program](media/ride.mp4) carving down a 1 degree slope (seed 500000). The
  slope is simulated by tilting gravity, so the floor looks level.

## The written program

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

## The trained policy

100 whole rides for each row, seeds 620000 to 620099, each with another random robot, in
a simulator it was not trained in. The duck starts at rest on the board, holds still for a
second, pushes off, rides for 6 to 9 s at 0.15 to 0.4 m/s to either side, brakes and
holds still again. A ride counts as a fall, and ends, as soon as anything but one foot sole
touches the floor:

| Ride | Reached half the speed or more | Never fell | Fell while braking | Whole ride done well |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 80 | 24 | 47 | 3 |
| Weak battery (6.6 V) | 73 | 22 | 47 | 5 |
| Slippery floor | 23 | 3 | 12 | 1 |
| Shoves of 0.1 m/s | 77 | 11 | 58 | 2 |
| Top speed (0.4 m/s) | 76 | 28 | 37 | 5 |

A repeat of the ordinary rides on seeds 910000 to 910099 came out alike: 76 reached half the
speed, 31 never fell and 4 were done well.

The first column also counts rides that fell later on. "Done well" also means that it stopped and stood with both feet on the board before and
after the ride.

- **Pushing works.** In the ordinary rides only the rear foot touched the floor, about 38%
  of the time, and the duck covered 1.8 m in the middle ride. It averaged 77% of the
  requested speed, rides with a fall included.
- **Braking doesn't.** Nearly half of the ordinary rides end there. The duck hardly ever
  tips over: in 48 of 50 such falls on seeds 700000 to 700099 a thigh or the top of a foot
  touched the floor, with the body still upright. The training didn't forbid that, so the
  duck learned to brake that way. With legs allowed on the floor, 71 of those 100 rides
  would have counted as safe instead of 21.
- **Other ways to give the stop command don't help.** Slowing down gradually, waiting for
  the right moment of a push, and handing over to the written program or to the home pose
  were tried. The best two did no better than the plain stop on 200 new rides beyond what
  luck explains, and every ride that reached a hand-over fell. It takes more training.
- **It doesn't steer.** How much it turns has little to do with the turn it is asked for
  (correlation 0.15).
- **The start is rough.** It drops into a crouch at once, and 10 to 15 of 100 rides end in the
  first second, before any push. It rides crouched too, with its body at about two thirds
  of its normal height.
- **The push is real but flattering.** All of it comes from the sole on the floor. The
  foot scuffs more than it plants, and it sinks up to 13 mm into the simulated floor, which
  a real floor won't allow. This test adds no sensor noise; with it, 42 instead of 53 of
  200 rides never fell.
- **More training made it worse.** Seven checkpoints were compared on seeds 610000 to
  610039. Round 2,500 was the best of them. By rounds 3,500 and 4,000 most ducks fell
  during the ride, although the training's own numbers looked fine when last checked at
  round 2,052. The GPU training taught it to get going more often than its first policy (80
  instead of 62 of 100), but not to fall less (24 and 27 never fell). The run was stopped at round 4,152 of 5,000.

All numbers, also of the other checkpoints, are in [`eval/trained.json`](eval/trained.json):
the comparison under `screen`, this table under `final`.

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

In the simulator only the straight middle of the deck, 108 mm, is solid. Its round ends
carry weight but nothing can touch them. That hardly matters for these rides: 0.6% of the
duck's floor contact went through them.

## How the written program works

[`rider.py`](../../src/mjlab_microduck/wonderduck/skateboard/rider.py) is plain
feedback, not a neural network. It uses the gyroscope and the direction of
gravity. Ankles and hips push against any forward or backward lean. To turn, it
asks for a small lean of up to 4 degrees: backward for left, forward for right.

## Repeat the measurements

```bash
uv run python -m mjlab_microduck.wonderduck.skateboard.evaluate \
  --out experiments/skateboard/eval/rider.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.skateboard.video ride.mp4

# The trained policy
uv run python -m mjlab_microduck.wonderduck.skateboard.sessions \
  policies/skateboard/policy.onnx --seed 620000 --out trained.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.skateboard.video push.mp4 \
  --policy policies/skateboard/policy.onnx --seed 620002
```

## Train the policy

The goal: a person puts the duck on the board. It holds still, pushes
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
- Neither way of riding has been connected to the robot's software yet.
- With the trained policy, hold the duck when it starts, because it crouches at once and can
  kick the board away.
- It doesn't steer. Give it a clear, straight lane of a few metres with a floor that grips.
- Its stop command is not a safe stop. Lift the duck off by its body, from above, while it
  still rides.
- Keep fingers away from the wheels and have a way to cut the power at hand. A leg can get
  caught between the board and the floor, and the servos would keep pushing.
- It cannot get on or off, so a person has to do that. The written program cannot brake.
