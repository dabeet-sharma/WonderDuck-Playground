# Running

The WonderDuck runs, with both feet off the ground between steps. It starts,
stops and turns on the same commands as its walk.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the run beside the stock walk, then slowed down](media/running.mp4)

## Results

100 random robots per test, seeds 700000 to 700099, 10 seconds each. The stock
walk is Hiwonder's `walking.onnx` at its top command of 0.4 m/s.

| | Run | Stock walk |
| --- | ---: | ---: |
| Speed | **1.09 m/s** | 0.31 m/s |
| First 2 m from a standstill | 2.3 s | 6.8 s |
| Time with both feet in the air | 27% | 0% |
| Stayed up, straight ahead | 100 of 100 | 100 of 100 |
| Stayed up, shoved three times at 0.25 m/s | 100 of 100 | 100 of 100 |
| Stayed up, halting straight from the sprint | 99 of 100 | 100 of 100 |
| Whole skill: stand, sprint, jog, stop, stand | 100 of 100 | not tested |
| Stayed up, turning at 0.8 rad/s all the way | 100 of 100 | 100 of 100 |
| Motor power | 10.3 W | 1.4 W |

Speeds are the middle result. The slowest robot ran at 0.94 m/s. The run also
goes slower on request: asked for 0.5 m/s, it does 0.52. Asked for 1.6 m/s, as in
the table, it does about 1.1, so that is its limit.

## Starting and stopping safely

The whole skill begins and ends with the duck standing still under Hiwonder's
standing policy. In that test the standing policy holds the duck for 2 seconds,
the run sprints for 4 seconds, slows to a 0.5 m/s jog for 1 second and is told to
stop, and after 1 more second the standing policy takes over again. All 100
robots ended upright and still, as did 200 of 200 more on seeds 740000 to 740199.
They moved 5 mm while waiting to start, covered about 1 m between the order to
slow down and standing, and tilted 0.7 degrees at most at the end.

The jog matters. Told to halt straight from the sprint, 1 to 3 robots in 100
fell, depending on the seeds. Two retrained policies that learned to halt from
the sprint did stop every time, but one fell more often when shoved (182 of 200
upright, against 200 of 200) and the other ran about 7% slower, so the released
policy stays and the jog is part of the skill.

On 100 other robots (seeds 910000 to 910099) all stayed up straight ahead, when shoved and through the whole skill.
Three fell when halting straight from the sprint, and three while turning at 0.8 rad/s.

Each robot has its own battery voltage (7.0 to 8.2 V), motor delay, floor grip,
weight and starting tilt. A steering command keeps it on course, as an operator
would; without one it drifts. The test runs in the repository's replay simulator,
not in the one used for training. All trials are in [`eval/`](eval).

Microduck Playground's released running policy, unchanged, fell in 100 of 100
trials on this robot. It asks for joint angles beyond the WonderDuck's limits,
which the robot's software cuts off.

## On the real robot

Not tried yet. Expect it to be slower and less steady than here.

- **Heat and battery.** The motors work about seven times harder than when
  walking. Start with runs of a few seconds and check the servo temperatures.
- **Speed limit.** Hiwonder's software caps the forward speed at 0.3 m/s. The run
  needs a higher `--max-linear`, set where the robot's `robotd` service is
  started. Raise it in steps, such as 0.5, 0.8, then 1.6.
- **Limp reflex.** The robot goes limp when it seems to be falling. By the same
  rule in simulation, the reflex stayed quiet in every run except the one fall.
- **Stopping.** Slow to about 0.5 m/s for a second before letting go of the
  stick. See [Starting and stopping safely](#starting-and-stopping-safely).
- **Space.** Use a flat floor with something soft at the end. The duck does not
  see obstacles.

[`policies/running/policy.onnx`](../../policies/running/README.md) takes the same
61 values and gives the same 14 joint targets as the walking policy, so it is
made for the walking slot. It only runs forwards: it was not trained to walk
backwards or sideways, or to move its head on command.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.running.evaluate --out result.json
uv run python -m mjlab_microduck.wonderduck.running.evaluate --walking --speeds 0.4
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.running.video running.mp4

# Drive it yourself in the browser
uv run replay-policy velocity policies/running/policy.onnx --velocity-limits 1.6 0 1
```

## Train

No graphics card is needed. [`fastsim.c`](../../src/mjlab_microduck/wonderduck/running/fastsim.c)
steps many robots at once in ordinary MuJoCo, with the same fitted servos as the
replay simulator. On a 4-core processor, training handles about 9,000 robot
steps per second. It needs `gcc`, and has only been run on Linux.

```bash
uv run python -m mjlab_microduck.wonderduck.running.train runs/running --minutes 90
uv run python -m mjlab_microduck.wonderduck.running.train runs/polish \
  --start runs/running/model_XXXXX.pt --minutes 20 --std 0.17 --entropy 0
```

Training starts from the weights of
[microduck-running](https://huggingface.co/HannesVonEssen/microduck-running) by
Hannes von Essen (Apache-2.0), which already know how to run. The released policy
took about 70 minutes in four rounds, and the rewards and joint limits were still
being adjusted between them, so these two commands will give a similar policy, not
the same one.

The rewards are in [`task.py`](../../src/mjlab_microduck/wonderduck/running/task.py):
follow the requested speed and turn, stay upright, leave the ground between steps,
and keep the joints calm and inside their limits.
