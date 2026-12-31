# Soccer

The duck finds the goal and a ball, walks around behind the ball and dribbles it
into the goal.

**Status:** both versions work in simulation. The learned version scores more often
and about twice as fast. Neither has run on a real robot.

There are two versions:

| Version | What it is | Status |
| --- | --- | --- |
| Planner | Steering rules on top of Hiwonder's released walking policy. No training needed. | Working in simulation. [Program for the robot](#on-the-robot) written and tested against a stand-in |
| Learned | The same walking policy, trained further with the ball's position as input. | [Trained](../../policies/soccer/README.md): 359 goals in 400 attempts, against 307 for the planner |

Videos of one scoring attempt, finding the goal itself, from the same start (seed 5000):
[learned](media/trained-goal.mp4) and [planner](media/goal.mp4).

## Results: learned

Both versions played the same 400 starts, told where the goal is and with the
camera limits described below. None of these starts was used to pick the policy.

| Same 400 starts (seeds 30000 to 30399) | Goals | Rate (95% interval) | Wide | Fell | Out of time | Median time to goal |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| **Learned** | **359/400** | **90% (86–92%)** | 40 | 1 | 0 | 8.2 s |
| Planner | 307/400 | 77% (72–81%) | 84 | 8 | 1 | 15.4 s |

On 83 starts only the learned version scored, and on 31 only the planner did.

The result was then checked on another computer with starts that nothing had
used before:

| 200 new starts each | Learned | Planner |
| --- | ---: | ---: |
| Told where the goal is (seeds 50000 to 50199) | 180 goals, 8.7 s | 150 goals, 15.1 s |
| Finds the goal itself (seeds 51000 to 51199) | 182 goals, 10.8 s | 168 goals, 19.7 s |

A third set of 200 starts (seeds 910000 to 910199, told where the goal is) gave
181 goals in 8.5 s for the learned version and 164 in 15.9 s for the planner.

The lead is smaller when the duck has to find the goal first, and with 200 starts
that gap of 14 goals is only just more than chance. The same attempt does not
play out identically on two computers: of 60 repeated attempts, 53 ended the
same way.

The policy is from round 750 of 3,000. More training made the duck faster but
not more accurate, and it fell more often:

| Round | Goals in 100 | Wide | Fell | Out of time | Median time to goal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (the walking policy) | 75 | 21 | 1 | 3 | 16.1 s |
| 250 | 81 | 18 | 0 | 1 | 10.1 s |
| 500 | 87 | 13 | 0 | 0 | 8.3 s |
| 750 | 84 | 15 | 1 | 0 | 8.5 s |
| 1000 | 84 | 16 | 0 | 0 | 7.8 s |
| 1500 | 77 | 20 | 1 | 2 | 7.4 s |
| 2000 | 80 | 16 | 4 | 0 | 7.1 s |
| 2500 | 78 | 19 | 3 | 0 | 6.5 s |
| 2999 | 85 | 11 | 4 | 0 | 6.4 s |

With 100 attempts, differences of a few goals are chance, so the script picks
the round whose neighbours also did well. The critic's error grew during the
whole run, from about 15 at round 200 to 561 at the end, and the cause is not
found yet. Training longer in the same way is unlikely to help before that is.
Every attempt is listed in [`eval/trained/`](eval/trained/).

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

# 2. Full run, then scoring of every checkpoint against the planner.
bash experiments/soccer/train_and_score.sh results
```

On an RTX 3080 Ti, 4,096 robots use 7.5 of 12 GB and train at about 27,000 steps a
second, so the 3,000 rounds take 2 hours 40 minutes. The script falls back to
2,048 robots if the GPU runs out of memory. While training, it scores the
checkpoints of rounds 500, 1000 and 1500 on the CPU and stops the run if fewer
than half of the attempts score. Afterwards it scores every checkpoint on 100 starts, picks one,
and compares it with the planner on 400 other starts. Each scoring worker needs
about 2 GB of memory. Progress is written to `logs/rsl_rl/wonderduck_soccer/`:

```bash
uv run --with tensorboard tensorboard --logdir logs/rsl_rl/wonderduck_soccer
```

What to look for:

- For the first 100 iterations only the critic learns, so play does not change.
- After that, `Episode_Termination/goal` should rise against `shot_wide`, and
  `fell_over` should stay near zero.
- Every penalty (`action_rate_l2`, `body_ang_vel`, `shot_wide`) must be zero or
  negative.

A policy is exported next to each checkpoint. To score one yourself, or the
trained policy in this repository:

```bash
uv run python -m mjlab_microduck.wonderduck.soccer.evaluate \
  --soccer policies/soccer/policy.onnx --attempts 200 --first-seed 50000
```

The first training run failed, and two things fixed it. The network's output is
now limited: the joint targets already stopped at the joint limits, but the
network also sees its own last output, and that loop grew until the run crashed.
And the walking rewards are small next to the ball rewards: with their usual
weights, standing still paid nearly as well as playing, and the duck stopped
scoring within 250 rounds.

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
  shots pay the most. The basic walking rewards are kept small.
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
