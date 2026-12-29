# Soccer

The duck finds the goal and a ball, walks around behind the ball and dribbles it
into the goal.

**Status:** the planner works in simulation, and the learned version is not trained yet. Neither has run on a
real robot.

There are two versions:

| Version | What it is | Status |
| --- | --- | --- |
| Planner | Steering rules on top of Hiwonder's released walking policy. No training needed. | Working in simulation. [Program for the robot](#on-the-robot) written and tested against a stand-in |
| Learned | The same walking policy, trained further with the ball's position as input. | Training task ready and checked; **not trained yet** |

[Video of one scoring attempt](media/goal.mp4) (planner, finding the goal itself, seed 5000).

## Results: planner

The pitch is flat, with a 70 mm ball and a goal 0.5 m wide. The ball starts
0.9 to 1.5 m from the goal line, and the duck starts 0.35 to 0.9 m from the
ball, on any side of it and facing any way. An attempt has 60 seconds. The first
time the ball crosses the line ends it, so a wide shot counts as a failure.

| Test | Goals | Rate (95% interval) | Wide | Fell | Out of time | Median time to goal |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Camera limits, finds the goal itself** | **155/200** | **78% (71–83%)** | 43 | 1 | 1 | 19.1 s |
| Camera limits, told where the goal is | 152/200 | 76% (70–81%) | 42 | 5 | 1 | 15.1 s |
| Finds the goal itself, whole body collides | 72/100 | 72% (63–80%) | 28 | 0 | 0 | 19.2 s |
| Exact ball and goal positions | 77/100 | 77% (68–84%) | 23 | 0 | 0 | 9.8 s |

The first row is how the robot program plays. The duck starts by turning on the
spot until it has seen both goal posts, and looks up at them again during play.
The differences between the rows are small enough to be chance.

The first row uses seeds 7000 to 7199, which were not used while choosing settings.
The other rows start at seed 5000. The goal search was adjusted on those seeds,
where the first row's test gives 160/200.
Every attempt is listed in [`eval/`](eval/).

Knowing the exact positions does not help, so eyesight is not what limits
the score. The misses are mostly shots that leave the foot at the wrong angle.
A gait made for walking has no way to aim a touch, which is the reason to train
the learned version.

"Camera limits" means a view from the head 48° wide and 62° high, 10 images a second,
150 ms of delay, noise that grows with distance, 10% of detections lost, and
drifting odometry. These numbers are estimates, apart from the field of view,
which uses the image size, focal length and sideways camera mount in Hiwonder's
runtime. (Results before this version used a view 62° wide and 48° high by
mistake.)

Repeat the main test (a few minutes on four CPU cores):

```bash
uv run python -m mjlab_microduck.wonderduck.soccer.evaluate --attempts 200 --first-seed 7000 --find-goal
```

## Train the learned version

This needs an NVIDIA GPU. On Windows, use WSL2 with Ubuntu, because the standard
PyTorch package for Windows has no CUDA support.

```bash
git clone https://github.com/dabeet-sharma/WonderDuck-Playground
cd WonderDuck-Playground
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
planner, which was told where the goal is; it has to beat 152 out of 200:

```bash
uv run python -m mjlab_microduck.wonderduck.soccer.evaluate \
  --soccer logs/rsl_rl/wonderduck_soccer/<run>/<run>.onnx --attempts 200 --first-seed 5000
```

## How the learned version works

- **It starts from the walking policy.** Before training, it plays like the
  planner: 79 goals in 100 attempts, against 69 for the planner on the same seeds,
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

`soccer/robot.py` plays the planner version on the real duck. It takes images from
the head camera, finds an orange ball and two blue goal posts, works out where
they are on the floor, and steers Hiwonder's own walking. Walking, balance and
fall handling stay with Hiwonder's software.

**It has only been tested against a stand-in for the robot's software**, with
simulated walking and generated camera images, using the message formats in
Hiwonder's published code. Expect to adjust things on the first day.

### What you need

- A light 70 mm ball (12 to 30 g) in strong orange.
- Two posts, 25 cm tall and about 5 cm wide, in strong blue, such as cardboard
  tubes wrapped in paper. Stand them 50 cm apart, measured between their centres.
- A flat floor with about 2.5 m of free space, and nothing else in orange or blue.
  The duck does not avoid obstacles. Keep it off tables and away from stairs.

### First day

1. Copy the program to the robot. It needs only Python and numpy. Replace
   `<user>@<robot>` with your robot's login:

   ```bash
   scp -r src/mjlab_microduck/wonderduck/soccer <user>@<robot>:
   ssh <user>@<robot>
   ```

   The login must be allowed to use the robot's sockets, which belong to the group
   `robot`. If you see "Permission denied", run `sudo usermod -aG robot $USER` and
   log in again.

2. Teach it your colours. Hold the ball about 20 cm in front of the camera, so
   that it covers the middle of the image, then do the same with a post:

   ```bash
   python3 -m soccer.robot learn-ball
   python3 -m soccer.robot learn-post
   ```

3. Check what it sees. This moves nothing:

   ```bash
   python3 -m soccer.robot watch
   ```

   Put the ball at measured spots on the floor. The printed position is metres
   forward and left of the duck. Go on only when it is right to within about 5 cm.
   Also check that both posts are counted.

4. Stand the duck up and play, with someone next to it:

   ```bash
   python3 -m soccer.robot play --seconds 20
   ```

   If it says control is in use, leave the driving page on the web console first.

   The duck first turns on the spot until it has seen both posts. To skip that,
   start it facing the goal and give the distance: `--goal-ahead 1.5`.

### Stopping it

- Press Ctrl-C. A stop sent from the robot's web page also ends the program.
- The gamepad cannot take over while the program is in control. Stop it first.
- The program stops by itself when the duck falls, when the camera or the robot's
  state is lost, 2.5 m from the start, after 60 seconds, and when the ball crosses
  the goal line.
- If the program crashes or the connection to the robot drops, Hiwonder's software
  takes control back and stops the walking in under a second.

### Try it without a robot

This plays one attempt in real time, with simulated walking and camera images:

```bash
uv run python tests/soccer_stand_in.py --seed 5000
```

The learned version cannot run on the robot yet: Hiwonder's software does not
fill its six ball inputs yet.
