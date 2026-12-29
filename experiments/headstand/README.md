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

## Can it get there from standing?

Yes in simulation. [`find_tip_over.py`](find_tip_over.py) searches for a motion
that takes the robot from standing onto its head. The one it found gets to 174
degrees in about 1.5 seconds, with a hardest knock of about 19 N on one average
robot. It is played without feedback, so the robot topples soon after. The
motion is saved in
[`headstand_motion.json`](../../src/mjlab_microduck/wonderduck/headstand_motion.json),
and training uses moments along it as practice starts.

## Train

This needs an NVIDIA GPU. On Windows, train inside WSL2. Run the short check
first.

```bash
# Short check on a CPU
uv run train Mjlab-Headstand-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full training on an NVIDIA GPU
uv run train Mjlab-Headstand-Flat-Wonderduck --env.scene.num-envs 4096
```

Training mixes four starts: standing, part-way over, a moment from the found
tip-over, and already on the head. Standing starts become more common as
training goes on. Joint targets stop at the joint limits, as they do in the
robot's own program, and every robot gets small random pushes. Watch
`Metrics/twist/longest_hold_s`; it covers all the starts, so judge the final
policy from standing starts only.

## Test from a standing start

```bash
uv run python experiments/headstand/evaluate.py PATH/model_9999.pt \
  --out experiments/headstand/eval/policy_seed101.json --video headstand.mp4
```

It reports how many robots reached the headstand, how many are still on their
head after 2, 5, 10 and 20 seconds, and how hard the head hit the floor. The
last checkpoint is not always the best one, so compare a few.

## Export and repeat the balance check

```bash
uv run scripts/export.py Mjlab-Headstand-Flat-Wonderduck \
  --checkpoint-file /path/to/model_N.pt --onnx-file headstand.onnx

uv run python experiments/headstand/balance_check.py fit
uv run python experiments/headstand/balance_check.py eval
MUJOCO_GL=egl uv run python experiments/headstand/balance_check.py video
```

Without a GPU, use `MUJOCO_GL=osmesa` for the video. It takes several minutes.
