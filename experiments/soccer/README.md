# Soccer

The duck finds a ball, walks around behind it and dribbles it into a goal.

There are two versions. **Simulation only so far; neither has run on a real robot.**

| Version | What it is | Status |
| --- | --- | --- |
| Planner | Steering rules on top of Hiwonder's released walking policy. No training needed. | Working in simulation |
| Learned | The same walking policy, trained further with the ball's position as input. | Training task ready and checked; **not trained yet** |

[Video of one scoring attempt](media/goal.mp4) (planner, camera limits on, seed 5000).

## Results: planner

The pitch is flat, with a 70 mm ball and a goal 0.5 m wide. The ball starts
0.9 to 1.5 m from the goal line, and the duck starts 0.35 to 0.9 m from the
ball, on any side of it and facing any way. An attempt has 60 seconds. The first
time the ball crosses the line ends it, so a wide shot counts as a failure.

| Test | Goals | Rate (95% interval) | Wide | Fell | Out of time | Median time to goal |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Camera limits on** | **156/200** | **78% (72–83%)** | 42 | 2 | 0 | 15.2 s |
| Exact ball position | 77/100 | 77% (68–84%) | 23 | 0 | 0 | 9.8 s |
| Camera limits, whole body collides | 74/100 | 74% (65–82%) | 22 | 1 | 3 | 16.2 s |

Seeds start at 5000 in every row and were not used while choosing settings.
Every attempt is listed in [`eval/`](eval/).

Knowing the ball's exact position does not help, so eyesight is not what limits
the score. The misses are mostly shots that leave the foot at the wrong angle.
A gait made for walking has no way to aim a touch, which is the reason to train
the learned version.

"Camera limits on" means a 62° by 48° view from the head, 10 images a second,
150 ms of delay, noise that grows with distance, 10% of detections lost, and
drifting odometry. These numbers are estimates, apart from the field of view,
which uses the image size and focal length in Hiwonder's runtime tests. The goal's
position is given at the start; finding the goal by camera is not covered.

Repeat the main test (a few minutes on four CPU cores):

```bash
uv run python -m mjlab_microduck.wonderduck.soccer.evaluate --attempts 200 --first-seed 5000
```

## Train the learned version

This needs an NVIDIA GPU. On Windows, use WSL2 with Ubuntu, because the standard
PyTorch package for Windows has no CUDA support.

```bash
git clone https://github.com/dabeet-sharma/wonderduck-playground
cd wonderduck-playground
uv sync --frozen

# 1. Short check. Always run this first.
uv run train Mjlab-Soccer-Flat-Wonderduck --env.scene.num-envs 64 --agent.max-iterations 5

# 2. Full run.
uv run train Mjlab-Soccer-Flat-Wonderduck --env.scene.num-envs 4096
```

If the GPU runs out of memory, use 2048 environments. Memory use and speed on a
GPU have not been measured. The full run is set to 3,000 iterations, which is a
first guess. Progress is written to `logs/rsl_rl/wonderduck_soccer/`:

```bash
uv run --with tensorboard tensorboard --logdir logs/rsl_rl/wonderduck_soccer
```

What to look for:

- For the first 100 iterations only the critic learns, so play does not change.
- After that, `Episode_Termination/goal` should rise against `shot_wide`, and
  `fell_over` should stay near zero.
- Every penalty (`action_rate_l2`, `body_ang_vel`, `shot_wide`) must be zero or
  negative.

A policy is exported next to each checkpoint. Score it on the same attempts as the
planner; it has to beat 156 out of 200:

```bash
uv run python -m mjlab_microduck.wonderduck.soccer.evaluate \
  --soccer logs/rsl_rl/wonderduck_soccer/<run>/<run>.onnx --attempts 200 --first-seed 5000
```

## How the learned version works

- **It starts from the walking policy.** Before training, it plays like the
  planner: 82 goals in 100 attempts, against 77 for the planner on the same seeds,
  a difference small enough to be chance. Training therefore improves a working player instead of
  starting from nothing.
- **Inputs and outputs keep the usual 61 and 14 values.** The walking command
  still carries the planner's steering, and the head command still points the
  camera. The six body-pose inputs, unused by walking, carry the ball:

  | Input | Meaning |
  | --- | --- |
  | 55, 56 | ball forward and left of the duck, in metres |
  | 57 | 1 when the ball has been seen in the last 1.5 s, otherwise all six are 0 |
  | 58, 59 | sine and cosine of the direction from ball to goal, seen from the duck |
  | 60 | sideways distance between the duck and the shooting line |

- **Rewards.** The ball getting closer to the goal, goals, and a penalty for wide
  shots, on top of the basic walking rewards.
- **Differences from the CPU test.** Training has no goal posts or net, and starts
  40% of attempts close behind the ball for extra practice at the touch.

## On the robot

The planner's output is an ordinary walking command, which the robot accepts as
`robot.move`. `soccer/planner.py` depends only on numpy so that it can be reused.
Still to write: a program that turns the robot's camera detections into ball
positions, and a way to know where the goal is. The learned version also needs
the runtime to fill the six ball inputs.

Use a light 70 mm ball. The simulation covers 12 to 30 g.
