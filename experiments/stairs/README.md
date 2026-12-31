# Stair climbing

Teach the WonderDuck to walk up a straight flight of stairs.

**Status: trained, in simulation only.** The policy in
[`policies/stairs`](../../policies/stairs/README.md) climbs flights of steps up
to 40 mm high, and a second one also [walks down](#climbing-down). Nothing has
run on a real robot.

[Watch it climb 30, 40 and 50 mm steps](media/stairs.mp4) (simulation, seeds 100, 100
and 101; the stairs are drawn narrower than in the tests). On seed 100 it falls
on the 50 mm steps, as it did in 7 of the 80 tries at that height.

## Results

Flights climbed out of 40, by the trained policy. Six steps per flight, seeds 20
to 59, which were not used to choose the checkpoint. Every miss was a fall. Raw
trials are in `eval/phase2_3000_120.json` and `eval/phase2_3000_90.json`.

| Step height | 120 mm treads | 90 mm treads |
|---|---|---|
| 0 mm (flat) | 40 | 40 |
| 20 mm | 40 | 40 |
| 30 mm | 40 | 40 |
| 40 mm | 39 | 39 |
| 45 mm | 38 | 39 |
| 50 mm | 38 | 35 |

Training went up to 40 mm, so 45 and 50 mm are taller than anything the policy
practised on. Before training, the published walking policy climbed 0 of 20
flights of 8 mm steps (see the baseline below).

### Choosing the checkpoint

Five checkpoints were compared on seeds 0 to 19 at 20, 30 and 40 mm on both
tread depths, 120 trials each: update 3,000 climbed 120, update 4,000 117,
update 5,000 119, update 5,500 113 and the last one 118. Update 3,000 was kept.
The later ones fell more often on the tallest steps, so longer training did not
help here. The table is in [`eval/checkpoints.txt`](eval/checkpoints.txt).

### Checks on the result

These were run afterwards on a different computer, on seeds 100 to 139, which
had not been used before.

| Check | Result | Raw trials |
|---|---|---|
| Twelve steps instead of six, 120 mm treads | 20 mm: 40/40, 30 mm: 40/40, 40 mm: 40/40 | `eval/cloud_12steps_120.json` |
| Twelve steps, 90 mm treads | 20 mm: 40/40, 30 mm: 40/40, 40 mm: 39/40 | `eval/cloud_12steps_90.json` |
| Harder steps, `--contact-time 0.02` | 20, 30 and 40 mm: 40/40 each | `eval/cloud_contact_0.02.json` |
| Hardest steps, `--contact-time 0.01` | 20, 30 and 40 mm: 40/40 each | `eval/cloud_contact_0.01.json` |
| The 40 mm, 120 mm tread test repeated (seeds 20 to 59) | 38/40, against 39/40 on the training computer | `eval/cloud_repeat_40_120.json` |

The harder steps matter because training uses soft contacts, in which a foot
sinks about a centimetre into the floor. A real step does not give way like
that, and the policy climbs just as well when it doesn't. The repeated test
shows that the same seed can end differently on another computer, so read
the counts as about one flight either way.

What the checks also showed, and what is still open:

- **The climb works the servos hard.** On 40 mm steps the leg joints peak at
  about 18 rad/s and 0.9 to 1.0 N·m, against about 6 rad/s and 0.4 N·m for the
  published walk on flat ground. The torque limit in the model is 1.08 N·m. A
  real servo may heat up or fall short.
- **The model lets a little of the robot pass through the steps.** Only the
  parts used in training collide. The ankle housings, which are not among them,
  overlapped a step edge by up to 5 mm in the checked climbs.
- **Not tested:** stopping partway up, starting at an angle of more than about
  15 degrees, steps that are not all the same, and pushes.

## How high a step is realistic

| Measurement | Result |
|---|---|
| Leg reach, trunk leaning back at most 6° | 42 mm step |
| Leg reach, trunk leaning back at most 20° | 51 mm step |
| Household stair, for comparison | about 180 mm |
| Highest step in the training curriculum | 40 mm |

`reach.py` searches for a pose that balances on the lower foot while the other
foot is level above the next tread, then checks the joint limits and collisions
in the full robot model. It is a planar, static estimate. A climb that uses
momentum or toe contact could go higher, and a real robot may manage less.

The practical target is a flight of steps 20 to 30 mm high, built to the robot's
scale. Household stairs would need a different approach or extra hardware.

## Baseline: the published walking policy

Hiwonder's `walking.onnx`, 20 trials per height (seeds 0 to 19), six steps with
120 mm treads. Raw trials are in
[`eval/walking_baseline.json`](eval/walking_baseline.json).

| Step height | Reached the top | Fell | Timed out |
|---|---|---|---|
| 0 mm (flat) | 20/20 | 0 | 0 |
| 4 mm | 3/20 | 0 | 17 |
| 8 mm | 0/20 | 0 | 20 |
| 12 mm | 0/20 | 11 | 9 |

## Train

Needs an NVIDIA GPU. The full run took about 5.3 hours on an RTX 3080 Ti (12 GB)
with 4,096 robots, at about 31,000 robot steps a second.

```bash
uv sync --locked

# Short check first
uv run train Mjlab-Stairs-Wonderduck --env.scene.num-envs 64 --agent.max-iterations 5

# Full run; the contact limits keep 4,096 robots within 12 GB
uv run train Mjlab-Stairs-Wonderduck --env.scene.num-envs 4096 \
  --env.sim.nconmax 48 --env.sim.njmax 300
```

Training starts from the published walking policy. Set
`WONDERDUCK_STAIRS_FROM_SCRATCH=1` to start from random weights instead. The
best checkpoint of the first run came after 3,000 of the 6,000 updates, so
compare several checkpoints instead of taking the last one.

Watch `Curriculum/stair_levels/*/mean_step_mm`, the average step height the
robots currently train on. It should fall briefly, then climb. A penalty that
turns positive means a reward is broken.

## Evaluate and export

Each saved checkpoint also writes an ONNX policy into its run folder.

```bash
uv run python experiments/stairs/evaluate.py path/to/policy.onnx --heights 10 20 30 40
uv run python experiments/stairs/evaluate.py path/to/policy.onnx --heights 20 --tread 90
uv run python experiments/stairs/reach.py

# Score on seeds that were not used to choose the checkpoint
uv run python experiments/stairs/evaluate.py path/to/policy.onnx --heights 30 40 --first-seed 20 --trials 40

# Film it (needs ffmpeg)
MUJOCO_GL=egl uv run python experiments/stairs/video.py stairs.mp4 --heights 30 40 50

# Harder steps than in training
uv run python experiments/stairs/evaluate.py path/to/policy.onnx --heights 30 40 --contact-time 0.01
```

Lower `--workers` if memory is short; each worker loads its own simulator and
uses about 3 GB. Do not run it beside training on the same computer.

## Climbing down

A second policy, [`updown.onnx`](../../policies/stairs/updown.onnx), walks down
the stairs as well as up, and stands still when the speed command stops. It was
trained from the climbing policy in the task `Mjlab-StairsUpDown-Wonderduck`.
Simulation only.

[Watch it go up 40 mm steps, then down 30 and 40 mm steps](media/stairs-updown.mp4)
(seeds 101, 100 and 101; the stairs are drawn narrower than in the tests).

Flights finished out of 40. Six steps per flight, seeds 20 to 59, which were not
used to choose the checkpoint, and two seconds of standing still at the end. The
climbing policy was put through the same trials. Every miss but two was a fall.
Raw trials are in [`eval/updown/`](eval/updown): `final_*.json` for the new
policy and `climber_*.json` for the climbing policy.

| | Step height | Up-and-down policy, 120 / 90 mm treads | Climbing policy, 120 / 90 mm treads |
|---|---|---|---|
| Down | 10 mm | 40 / 40 | 39 / 40 |
| Down | 20 mm | 40 / 40 | 32 / 27 |
| Down | 30 mm | 40 / 40 | 13 / 13 |
| Down | 40 mm | 40 / 40 | 3 / 3 |
| Up | 20 mm | 40 / 40 | 40 / 40 |
| Up | 30 mm | 40 / 40 | 40 / 40 |
| Up | 40 mm | 39 / 34 | 38 / 40 |

Going down went from 6 of 80 flights to 80 of 80 at 40 mm. Going up is the same
to 30 mm, and a little worse at 40 mm: 73 of 80 against 78. So
[`policy.onnx`](../../policies/stairs/policy.onnx) stays the better pure climber,
and `updown.onnx` is the one to use when the duck also has to come back down.

Checks afterwards on seeds 100 to 139, 120 mm treads, which nothing had used:

| Check | Down | Up | Raw trials |
|---|---|---|---|
| Twelve steps instead of six | 30 mm: 40/40, 40 mm: 34/40 | 30 mm: 40/40, 40 mm: 37/40 | `cloud_*_12steps.json` |
| Hardest steps, `--contact-time 0.01` | 30 mm: 40/40, 40 mm: 39/40 | 30 mm: 40/40, 40 mm: 37/40 | `cloud_*_contact_0.01.json` |

A repeat of the first table on 80 other flights each (seeds 910000 to 910039, both tread
depths) finished 80 of 80 down and 79 of 80 up at 30 mm, and 77 of 80 in either direction
at 40 mm.

What to keep in mind:

- **30 mm is the safe height in both directions.** At 40 mm a long flight still
  ends in a fall about one time in nine.
- **It stands lower.** After a flight it stands still and upright, with the
  trunk about 1.5 cm lower than the climbing policy holds it.
- **The checkpoints were tested on two computers.** Four on the training
  computer and the last two, including the one chosen, on another, after the
  first ran out of memory. The same trial can end differently on another
  computer, by about one flight in 40.
- **Not tested:** stopping partway, turning round on the stairs, uneven steps
  and pushes. Someone still has to point the duck at the stairs.

### How it was trained

Robots walk up or down, each in one direction for the whole run, six in ten
down. Descending robots start on the landing or partway down, facing downhill.
Every robot is told to stand still once it is 30 cm past the end of the flight,
and one command in eight is a stop wherever it is. Training took 4,000 updates
in 4 hours on an RTX 3080 Ti, and the last checkpoint was kept: of the six
tested on seeds 0 to 19 it finished 119 of 120 climbs and 120 of 120 descents at
20, 30 and 40 mm (`pick_*.json`).

```bash
# Train; about 4 hours on an RTX 3080 Ti
uv run train Mjlab-StairsUpDown-Wonderduck --env.scene.num-envs 4096 \
  --env.sim.nconmax 48 --env.sim.njmax 300 --agent.max-iterations 4000

# Test walking down, then standing still for two seconds
uv run python experiments/stairs/evaluate.py policies/stairs/updown.onnx --heights 20 30 40 --down --stand 2
```

[`run_updown.sh`](run_updown.sh) does the whole job unattended: it waits for the
graphics card, trains, stops a run that is going nowhere, and then tests the
checkpoints on the processor. Give the tests a computer with nothing else on it:
beside another training they ran a 15 GB machine out of memory.

Before this training, the climbing policy's descents on seeds 0 to 19 are in
[`eval/down_baseline.json`](eval/down_baseline.json).

## How the task works

- **Blind policy.** The policy gets the same 61 values as the walking policy and
  no view of the steps, so it needs no new sensor on the robot. Only the
  training critic is told where the steps are.
- **Curriculum.** Ten levels from 4 to 40 mm, on 120 mm and 90 mm treads, plus
  flat ground. Reaching the landing raises the level; getting stuck lowers it.
- **Starts.** Half the episodes begin on the approach and half partway up.
- **Rewards.** One payment per new tread each foot stands on, with costs for low
  swings, pushing into a riser, and touching the stairs with anything else.
- **Steering.** The yaw command points the robot back uphill, as an operator
  would. The policy does not find the stairs by itself.

Climbing down has its own policy; see above.
