# Riding a bicycle

WonderDuck pedals a [small printed bicycle](../../hardware/bicycle/README.md), keeps it upright and steers it with its head.

**Status:** works in simulation with a written program; nothing is trained. The bicycle has not been built, and
nothing has run on a real robot.

[![The duck riding its bicycle in simulation](media/bicycle.jpg)](media/bicycle.mp4)

[Watch the video](media/bicycle.mp4).

## How it rides

Nothing is trained, so there is no GPU run to wait for. A short program does what a cyclist does, 50 times a second:

- **Pedalling.** The feet are strapped to the pedals, so the leg joints show where the cranks are. The program aims both
  feet a little further round the circle. The servos give like springs, so aiming further pushes harder.
- **Balancing.** It steers toward the side the bicycle is falling to, more strongly at low speed.
- **Turning.** It leans into the turn first, then steers to hold it.

It uses only the gyro, gravity direction, joint angles and joint speeds that every WonderDuck policy gets, and the requested
speed and turn. It stops when asked for zero speed. It is exported as an ONNX skill with the same inputs and outputs as
Hiwonder's policies.

## Results in simulation

100 rides of 10 seconds for each row (seeds 500000 to 500099, not used while tuning). Every ride changes the battery voltage,
servo strength, weight, balance, tire grip, bearing friction, delay and sensor errors. "Upright" means it never leaned more
than 35 degrees.

| Ride | Upright | Median speed |
| --- | --- | --- |
| Side wheels at 3 mm, from a standstill, asked for 0.4 m/s | 100 of 100 | 0.39 m/s |
| Side wheels at 6 mm, from a standstill, asked for 0.5 m/s | 100 of 100 | 0.50 m/s |
| The same, turning left and right at 0.3 rad/s | 100 of 100 | 0.50 m/s |
| The same, shoved sideways at 0.2 m/s every two seconds | 100 of 100 | 0.49 m/s |
| No side wheels, rolling start, 0.5 m/s | 99 of 100 | 0.50 m/s |
| No side wheels, rolling start, 0.4 m/s | 79 of 100 | 0.39 m/s |
| No side wheels, 0.5 m/s, shoved at 0.1 m/s every two seconds | 46 of 100 | 0.50 m/s |

So it balances by itself at 0.5 m/s, but a small shove can tip it. In simulation the side wheels caught every one of those tips. When not
shoved, the median ride does not touch the floor with them after the first three seconds. Full results:
[`eval/results.json`](eval/results.json).

## Run it

No GPU is needed.

```bash
uv run python -m mjlab_microduck.wonderduck.bicycle.evaluate --output experiments/bicycle/eval/results.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.bicycle.record bicycle.mp4
uv run python -m mjlab_microduck.wonderduck.bicycle.skill bicycle.onnx
uv run --with pytest pytest -q tests/test_bicycle.py
```

The evaluation takes about eight minutes on four CPU cores. The first two commands need Linux or macOS.

## First rides on the real robot

This part is a plan. It has not been tried.

1. Build the bicycle and do its [assembly checks](../../hardware/bicycle/README.md#assembly), with the side wheels low.
2. Export the skill and register it with `robot.setSkill`, as
   [`reaction.py --install`](../../src/mjlab_microduck/wonderduck/picked_up/reaction.py) does for its own. Check that the
   robot's software passes speed and turn requests to a running skill. This has not been confirmed.
3. Hold the bicycle with its wheels in the air and ask for 0.2 m/s. The pedals should turn forward. Tilt it to the left: the
   handlebars should turn left. If either goes the wrong way, stop.
4. Ride on a hard, flat floor with nothing breakable nearby, walk alongside, and keep fingers away from the cranks.
5. Raise the side wheels to 6 mm once it rides without leaning on them.

## Limits

- The simulated duck is held to the pedals and saddle perfectly. Real straps give, which will make pedalling less exact.
- The play between pegs and helmet is a guess of 0.6 degrees each way, and the handlebars don't bend in the simulation.
- It needs speed. Asked for 0.3 m/s, it leans on its side wheels much of the time.
- It does not hold a straight line by itself. Someone has to steer it, or a program that watches where it goes.
- It can't get on, get off or start again after lying on its side.
