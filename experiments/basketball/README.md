# Balancing on a basketball

The WonderDuck stands on top of a free-rolling size 7 basketball and keeps its
balance through small pushes.

**Status: trained, in simulation only.** The [policy](../../policies/basketball/README.md)
was still on the ball after 60 seconds in 95.9% of 3,072 tries. A second policy,
[trained for steering](#steering), moves where it is told at about half the
requested speed and falls a little more often. A third, [for getting off](#getting-on-and-off),
dives off the ball and ends standing in 596 of 600 tries. Nothing can climb onto
the ball yet: someone has to place the robot on top. Nothing here has
run on a real robot.

[Watch 20 seconds of it](media/basketball.mp4) (simulation, seed 404).

## Results

| Controller | Trials | Up after 1 s | Up after 2 s | Up after 5 s | Up after 10 s | Mean time up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standing pose, no policy | 384 | 5.5% | 0% | 0% | 0% | 0.72 s |
| Microduck's policy, unchanged | 192 | 96.4% | 67.2% | 11.5% | 0.5% | 2.91 s |
| **Trained policy** | 3,072 | 100% | 99.97% | 99.9% | 99.6% | 58.8 s |

The trained policy's tries ran for 60 seconds: 98.8% were up after 20 seconds,
98.0% after 30 and 95.9% after 60.

**What this policy can't do: steer.** The [steering policy](#steering) below is
the fix. This one was asked for speeds of up to 0.15 m/s
forward, 0.10 m/s sideways and turns of up to 0.5 rad/s. Its average error was
0.08 m/s in both directions, about what ignoring the request would give, and
1.37 rad/s in turning, because it keeps spinning while it balances.

The second row is the
[policy released](https://huggingface.co/HannesVonEssen/microduck-basketball)
for the similar Microduck, run on the WonderDuck model without any retraining.
It balances, but not for long; training started from it. On its own robot, its author
[reports](https://github.com/Vottivott/microduck-playground/tree/main/experiments/basketball)
97% of simulated trials still up after 60 seconds.

All trials had random speed commands and random pushes of up to 0.09 m/s every
0.5 to 1 seconds. The first two rows are split evenly over seeds 101, 202 and
303, and the last over 404, 505 and 606, which were not used to choose the
policy. The first row's trials ran for 3 seconds, by which time every robot had
fallen, and the second row's for 10. Means count robots still up as the full
test length. Per-seed results are in [`eval/`](eval).

## Steering

[Watch the steering policy follow six requests](media/basketball-steering.mp4)
(simulation, seed 404).

A second training stage continued from the policy above with rewards that pay
for following the requested speed. Both policies then ran 3,072 tries of 60
seconds on seeds 707, 808 and 909, with the same random requests and pushes.

| | Balance policy | [Steering policy](../../policies/basketball-steer/README.md) |
| --- | ---: | ---: |
| Up after 10 s | 99.2% | 98.4% |
| Up after 60 s | 94.3% | 91.8% |
| Forward request followed | 8% | 46% |
| Sideways request followed | 6% | 46% |
| Turn request followed | 5% | 49% |
| Average turning error | 1.37 rad/s | 0.36 rad/s |

"Followed" is the share of the requested speed that the robot actually moved
at, on average: 100% is doing exactly as asked and 0% is ignoring the request.
So the steering policy goes the right way at about half the requested speed, and
it has nearly stopped the constant turning. It pays for that with more falls:
8.2% of tries ended within a minute, against 5.7%. Use the balance policy to
stay up as long as possible, and the steering policy to move the ball around.

Steering is set aside for now. More training is planned for later, to follow the requests
more closely.

The steering policy is round 2,500 of 4,000. It was chosen on seed 1000 as the
best follower among the rounds that kept at least 93% up there; on the three new
seeds it kept 91.8% up. The last round followed a little better (52% against 46%
on seed 1000) and kept 92.0% up. All 16 results are in [`eval/steer/`](eval/steer).

## Getting on and off

**Getting on is not solved.** The duck can lift one foot 4.6 cm above the other,
and the top of the ball is 24 cm up, so it cannot step on from the floor. Someone
has to place it.

**Getting off works, roughly.** [`down.onnx`](../../policies/basketball/down.onnx)
runs for 1.5 seconds straight after either ball policy, then Hiwonder's standing
policy takes over. The duck leans forward over the ball, slides down it onto the
floor and gets back up. It is a dive more than a step: the body still meets the
floor.

[Video](media/basketball-step-down.mp4): one trial from the check below.

| 600 random robots, seed 910000 | Standing at the end | Body knock, middle trial | 9 in 10 below | Hardest |
| --- | --- | --- | --- | --- |
| Step-down, then standing policy | 596 | 44 N | 62 N | 130 N |
| Standing policy straight away | 447 | 99 N | 130 N | 187 N |

Each trial starts at one of 600 moments recorded from the two ball policies, with
random servo delay, battery voltage, joint friction, grip, weight and sensor
errors. The numbers are in [`eval/step_down.json`](eval/step_down.json).

```bash
uv run python experiments/basketball/step_down_check.py
uv run python -m mjlab_microduck.wonderduck.ball_dismount.search stepdown.json --minutes 10
uv run python -m mjlab_microduck.wonderduck.ball_dismount.train runs/down --example stepdown.json \
  --minutes 5 --std 0.08 --entropy 0 --rate 1e-4
```

It was made on a 4-core processor without a GPU. A search first tries leg, neck
and head motions and keeps the gentlest ([`search.py`](../../src/mjlab_microduck/wonderduck/ball_dismount/search.py)),
then a small network learns to copy that motion from what the robot senses.
Longer training and a longer search did not make it gentler. A knock of 44 N is
about three times the headstand's come-down, so first tries on a robot need a soft
mat. A cleaner way down, feet first, probably needs the ball policy itself to
learn it.

## Train

This needs an NVIDIA GPU. A full run is about 786 million steps, which took
about 8 hours on an RTX 3080 Ti at roughly 28,000 steps per second. 4,096 robots
fit in its 12 GB of memory. On Windows, train inside WSL2, because the PyTorch
version installed on Windows itself has no GPU support. Run the short check first.

```bash
uv sync --frozen
uv run train Mjlab-Basketball-Flat-Wonderduck \
  --env.scene.num-envs 4096 --agent.max-iterations 5

# Start from Microduck's released policy
uv run python scripts/prepare_basketball_start.py start.pt
MICRODUCK_WARM_START=1 uv run train Mjlab-Basketball-Flat-Wonderduck \
  --init-checkpoint start.pt

# Or learn from scratch
uv run train Mjlab-Basketball-Flat-Wonderduck
```

The trained policy came from the first of the two full commands. Learning from
scratch has not been tried. Balance stopped improving about halfway: of six
checkpoints between 2500 and 7999, tested for 20 seconds, 4000 and 5750 did best.
Over 60 seconds, 4000 won with 95.6% still up against 92.6%.

If the GPU runs out of memory, add `--env.scene.num-envs 2048`. Checkpoints go
to `logs/rsl_rl/wonderduck_basketball/` every 250 iterations, each with an ONNX
export. Follow progress with
`uv run --with tensorboard tensorboard --logdir logs/rsl_rl`:
`Curriculum/ball_assist` should climb from 0 towards 5, where the ball is free.

Continue from a checkpoint with `--init-checkpoint PATH/model_XXXX.pt`.

### Steering stage

`Mjlab-Basketball-Steer-Flat-Wonderduck` is the second stage that trained the
[steering policy](#steering), in 3 hours 52 minutes on the same GPU. It continues from the first policy with
the same robot, ball, sensors and commands, pays more for following the requested
speed, and charges for turning errors. The first task paid 80% of the tracking
reward for ignoring its fastest forward command; this one pays 11%.

```bash
experiments/basketball/train_steer.sh PATH/model_4000.pt
```

`share_of_command_followed` in the evaluation output shows how well it steers:
1 is following the request fully, 0 is ignoring it.

## Evaluate

```bash
for seed in 101 202 303; do
  uv run python scripts/eval_basketball.py PATH/model_7999.pt \
    --seed $seed --out experiments/basketball/eval/policy_seed$seed.json
done

# Watch one robot
uv run python scripts/eval_basketball.py PATH/model_7999.pt \
  --num-envs 1 --seconds 30 --out /tmp/one.json --video basketball.mp4
```

The last checkpoint is not always the best one, so compare a few.

## How it works

- **What the policy sees:** the gyroscope, gravity direction, joint positions
  and speeds, its last action and the requested speed. It never sees the ball.
  An LSTM (a network with memory) has to infer the ball's motion from how the
  robot moves. `Mjlab-Basketball-BallState-Flat-Wonderduck` is a reference
  variant whose policy does see the ball, for telling a balance problem from a
  sensing problem.
- **Learning in stages:** at first, virtual springs steady the ball and the
  trunk. They fade out in six levels as each simulated robot stays up longer.
  Evaluation always uses none.
- **Reward:** staying upright and centred over the ball, both soles on the ball,
  standing tall, following the requested speed, and small, smooth movements.
- **Ball:** 0.24 m across and 0.62 kg, with the inertia of a hollow shell. Its
  friction varies between 0.6 and 1.3.
- **Joint limits:** joint targets stop at the joint limits, as they do in the
  robot's own program.
- **Robot:** Hiwonder's model with calibrated servos, plus the same sensor noise
  and variation in servo delay, friction, weight and balance as the walking task.

## Before trying it on the robot

- The policy starts on top of the ball. It does not climb on, so someone has to
  place it. To get off, run `down.onnx` for 1.5 seconds and then the standing
  policy, over a soft mat. Whether the robot's own program can chain policies like
  this is untested.
- The exported ONNX file has memory: inputs `obs`, `h_in`, `c_in` and outputs
  `actions`, `h_out`, `c_out`. The robot's software has to feed the memory back
  at every step, 50 times a second, and zero it at each start. This has not been
  checked against the WonderDuck's software.
- The simulated ball is rigid. A real one gives a little, so pump it up firmly.

## Credit

The task is a port of the basketball experiment in
[Microduck Playground](https://github.com/Vottivott/microduck-playground) by
Hannes von Essen / Vottivott (Apache-2.0). The released policy is
Apache-2.0 as well; the trained policy here started from its weights. The ball model, robot, spawn pose,
friction variation, evaluation script and tests are specific to this repository.
