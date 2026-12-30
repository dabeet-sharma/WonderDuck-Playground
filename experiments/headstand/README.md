# Headstand

The WonderDuck tips forward from standing, stops on the flat top of its head
with both legs up, stays balanced there, and comes back down onto its feet when
told to.

**Status:** trained, in simulation only. Nothing here has run on a real robot.

![The WonderDuck tipping onto its head, holding it, and coming back down onto its feet](../../media/skills/headstand.gif)

[Video](media/headstand.mp4): one trial from the come-down check below.

## Results

The [trained policy](../../policies/headstand/README.md) starts from standing.
It throws itself forward, is on its head in about 0.8 seconds, and stays there
until it is switched off.

| Test, 100 random robots each, 20 s | Got onto the head | Held to the end | Hardest knock, median |
| --- | ---: | ---: | ---: |
| Headstand | 100 | 100 | 35 N |
| Weak battery (6.6 V) | 100 | 100 | 39 N |
| Slippery floor (grip 0.4) | 100 | 100 | 41 N |
| Shoved once (0.1 m/s) | 100 | 100 | 35 N |

These come from [`replay_check.py`](replay_check.py), on seeds 800000 to 800099.
It runs on a different simulator from the one used for training, and follows
what the robot does: Hiwonder's standing policy holds the duck, then the
headstand policy takes over. "Held" means it was on its head alone at every
check from 2 seconds on. The hardest knock in any trial was 50 N. All trials are
in [`eval/replay_check.json`](eval/replay_check.json).

In the training simulator, with small pushes, 1,020 of 1,024 robots were on
their head after 20 seconds ([`eval/policy_seed101_5000.json`](eval/policy_seed101_5000.json)).

**The last checkpoint was not the best.** Training ran for 10,000 updates. In
the training simulator the final policy looked best, with 1,023 of 1,024. In the
second simulator it tipped right over onto its back in about one trial in
seven, and update 7,500 in one in fourteen. Update 5,000 never did, so that is
the one released. The comparison used seeds 1000 to 1099, which are not part of
the score.

## Coming back down

A second, small policy takes the duck off its head the way it went up. It tips
the duck back over its front, puts the feet down in a deep crouch with the head
resting on the floor, and after a second and a half hands over to Hiwonder's
standing policy, which straightens it up.

| Test, 100 random robots each | Stood up | Came back over its front | Feet down after | Hardest knock, median | Hardest knock, worst |
| --- | ---: | ---: | ---: | ---: | ---: |
| Come down | 100 | 100 | 0.4 s | 13 N | 19 N |
| Come down, weak battery (6.6 V) | 100 | 100 | 0.4 s | 12 N | 17 N |
| Come down, slippery floor (grip 0.4) | 100 | 100 | 0.3 s | 17 N | 22 N |
| For comparison: just switching to the standing policy | 100 | 0 | 1.0 s | 39 N | 72 N |

Without it the duck still ends up standing, but it topples first. With it, no
trial had a knock over 30 N, against 85 of 100 without. For scale, the head
carries about 8 N in a quiet headstand. These are from `replay_check.py` too, on
seeds 800000 to 800099, after 4 to 7 seconds on the head; all trials are in
[`eval/come_down.json`](eval/come_down.json). The duck is fully upright about two
seconds after the command, as in the video.

An earlier come-down was free to pick its own way and rolled the duck on over
onto its back: 100 of 100 stood up as well, but with the feet down only after
2.0 s and a knock of 16 N. This one counts going on over as a failure and is
paid for turning back. Train with `--any-way` for the old behaviour.

It was trained on a processor in 55 minutes, with the three policies taking
turns as they do on the robot:

```bash
uv run python experiments/headstand/record_hold_states.py   # moments of the headstand to start from
uv run python -m mjlab_microduck.wonderduck.headstand_down.train runs/down --minutes 55
uv run python experiments/headstand/replay_check.py --down runs/down/model_XXXXX.onnx \
  --tests "come down" topple --seed 1000
```

The come-down is paid for how soon the duck stands again and charged for the
hardest knock on the way. Four checkpoints were compared on seeds 1000 to 1099,
which are not part of the score; all four brought 100 of 100 back over the
front, and the one after 700 updates had the softest knocks.

Not covered: a real floor, the real robot's head shell, and whether the robot's
own program can switch between the three policies like this. The head rests
on the floor during the crouch, so the duck is not on its feet alone until the
standing policy takes over.

## Before training: can it balance on its head?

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

## Before training: can it get there from standing?

Yes in simulation. [`find_tip_over.py`](find_tip_over.py) searches for a motion
that takes the robot from standing onto its head. The one it found gets to 174
degrees in about 1.5 seconds, with a hardest knock of about 19 N on one average
robot. It is played without feedback, so the robot topples soon after. The
motion is saved in
[`headstand_motion.json`](../../src/mjlab_microduck/wonderduck/headstand_motion.json),
and training uses moments along it as practice starts.

## Train

This needs an NVIDIA GPU. The full run took 8 hours on an RTX 3080 Ti, with
4,096 robots at about 32,000 to 38,000 steps per second, using 9 GB of its
memory. On Windows, train inside WSL2. Run the short check first.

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
last checkpoint is not always the best one, so compare a few, and compare
them in the second simulator too:

```bash
uv run python experiments/headstand/replay_check.py --policy headstand.onnx \
  --tests headstand --seed 1000
MUJOCO_GL=egl uv run python experiments/headstand/replay_check.py --video headstand.mp4
```

## Export, and repeat the balance check

```bash
uv run scripts/export.py Mjlab-Headstand-Flat-Wonderduck \
  --checkpoint-file /path/to/model_N.pt --onnx-file headstand.onnx

uv run python experiments/headstand/balance_check.py fit
uv run python experiments/headstand/balance_check.py eval
MUJOCO_GL=egl uv run python experiments/headstand/balance_check.py video
```

Without a GPU, use `MUJOCO_GL=osmesa` for the video. It takes several minutes.
