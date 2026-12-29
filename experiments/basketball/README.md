# Balancing on a basketball

The WonderDuck stands on top of a free-rolling size 7 basketball, keeps its
balance through small pushes, and rolls the ball slowly on command.

**Status: the training task is ready, but no policy has been trained for the
WonderDuck yet.** All numbers below come from simulation. Nothing here has run
on a real robot.

## Results so far

| Controller | Trials | Up after 1 s | Up after 2 s | Up after 5 s | Up after 10 s | Mean time up |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standing pose, no policy | 384 | 5.5% | 0% | 0% | 0% | 0.72 s |
| Microduck's policy, unchanged | 192 | 96.4% | 67.2% | 11.5% | 0.5% | 2.91 s |

The second row is the
[policy released](https://huggingface.co/HannesVonEssen/microduck-basketball)
for the similar Microduck, run on the WonderDuck model without any retraining.
It clearly balances, but not for long, so it is a starting point and not a
usable policy. On its own robot, its author
[reports](https://github.com/Vottivott/microduck-playground/tree/main/experiments/basketball)
97% of simulated trials still up after 60 seconds.

Trials are split evenly over seeds 101, 202 and 303, with random speed commands
and random pushes of up to 0.09 m/s every 0.5 to 1 seconds. The first row's
trials ran for 3 seconds, which every robot had fallen before, and the second
row's for 10. Its mean counts the one robot still up as 10 seconds. Per-seed
results are in [`eval/`](eval).

## Train

This needs an NVIDIA GPU. Run the short check first; it also prints the steps
per second. A full run is about 786 million steps, so dividing by that speed
gives the training time.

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

Starting from the released policy should need fewer steps than learning from
scratch, but that has not been measured. Evaluate the checkpoints as they appear
and stop once they no longer improve.

If the GPU runs out of memory, add `--env.scene.num-envs 2048`. Checkpoints go
to `logs/rsl_rl/wonderduck_basketball/` every 250 iterations, each with an ONNX
export. Follow progress with
`uv run --with tensorboard tensorboard --logdir logs/rsl_rl`:
`Curriculum/ball_assist` should climb from 0 towards 5, where the ball is free.

Continue from a checkpoint with `--init-checkpoint PATH/model_XXXX.pt`.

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

- The policy starts on top of the ball. It does not climb on, and it cannot
  recover from the floor, so someone has to place it and catch it.
- The exported ONNX file has memory: inputs `obs`, `h_in`, `c_in` and outputs
  `actions`, `h_out`, `c_out`. The robot's software has to feed the memory back
  at every step, 50 times a second, and zero it at each start. This has not been
  checked against the WonderDuck's software.
- The simulated ball is rigid. A real one gives a little, so pump it up firmly.

## Credit

The task is a port of the basketball experiment in
[Microduck Playground](https://github.com/Vottivott/microduck-playground) by
Hannes von Essen / Vottivott (Apache-2.0). The released policy is
Apache-2.0 as well; it is downloaded, not stored here. The ball model, robot, spawn pose,
friction variation, evaluation script and tests are specific to this repository.
