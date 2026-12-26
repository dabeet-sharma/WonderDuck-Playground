# Headstand

The goal is for the WonderDuck to tip forward from standing, stop on the flat
top of its head with both legs up, and stay balanced there.

**Status:** the training task is ready, but the full policy has not been
trained yet. A balance check in simulation shows the pose can be held. Nothing
here has run on a real robot.

## Can it balance on its head?

Yes in simulation, if it keeps correcting itself.
[`balance_check.py`](balance_check.py) starts the robot already upside down and
uses simple linear feedback, not a trained policy. It includes Hiwonder's fitted
motor model, 15 to 30 ms of command delay, and small random errors in the
starting pose and the tilt reading.

| 64 random starts, seeds 900000 to 900063 | Held for 10 s | Median hold |
| --- | --- | --- |
| No feedback | 1 | 0.74 s |
| Feedback | 64 | 10 s |
| Feedback, random push (5 cm/s spread) after 2 s | 52 | 10 s |
| Feedback, random push (10 cm/s spread) after 2 s | 32 | 8.16 s |

The numbers are in [`eval/balance_check.json`](eval/balance_check.json), and
[this video](media/balance_check.mp4) shows seed 900001, one of the starts that
survived the 5 cm/s push.

The check does not cover tipping over from standing, floors with other friction,
or differences between the simulated and real robot.

## Pose

Measured on Hiwonder's collision model:

- The head has a nearly flat strip on top, about 50 mm front to back and 12 to
  15 mm wide. In the goal pose the centre of mass is about 13 mm inside the
  strip's nearest front or back edge and 130 mm above the floor.
- Sideways, the head acts like a rounded dome. A tilt grows on its own, so the
  robot must correct with its neck and hips.
- The body is rotated 174 degrees from standing. The robot counts a headstand
  as reached at 170 degrees.

The joint angles are in
[`headstand_pose.py`](../../src/mjlab_microduck/wonderduck/headstand_pose.py).

## Fits the robot's built-in headstand slot

Hiwonder's robot software (`Hiwonder/wonderduck`, commit `ef02deb`) already has
a headstand skill, but it comes without a policy. The training task matches
what that skill expects:

- The policy receives the body rotation as a fraction of a full turn, and a flag
  that stays on once the headstand is reached.
- The exported file is marked `command_encoding = headstand_phase`. The robot
  refuses a headstand policy without it.
- Training starts from the same action history the robot fills in when the skill
  begins.

The robot's fall protection is paused while the skill runs, so the first real
attempts need a soft surface and a hand ready to catch it. This task does not
teach the robot to come back down.

## Train

```bash
# Short check on a CPU
uv run train Mjlab-Headstand-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full training on an NVIDIA GPU
uv run train Mjlab-Headstand-Flat-Wonderduck --env.scene.num-envs 4096
```

Training mixes three starts: standing, part-way over, and already on the head.
Standing starts become more common as training goes on. Watch
`Metrics/twist/longest_hold_s`; it covers all three starts, so judge the final
policy from standing starts only.

## Export and repeat the balance check

```bash
uv run scripts/export.py Mjlab-Headstand-Flat-Wonderduck \
  --checkpoint-file /path/to/model_N.pt --onnx-file headstand.onnx

uv run python experiments/headstand/balance_check.py fit
uv run python experiments/headstand/balance_check.py eval
MUJOCO_GL=egl uv run python experiments/headstand/balance_check.py video
```

Without a GPU, use `MUJOCO_GL=osmesa` for the video. It takes several minutes.
