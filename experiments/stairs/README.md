# Stair climbing

Teach the WonderDuck to walk up a straight flight of stairs.

**Status: ready to train, not trained yet.** Everything below is simulation.
There is no climbing policy so far, and nothing has run on a real robot.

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

Needs an NVIDIA GPU. So far these commands have only been run on Linux, on a CPU.

```bash
uv sync --locked

# Short check first
uv run train Mjlab-Stairs-Wonderduck --env.scene.num-envs 64 --agent.max-iterations 5

# Full run; lower num-envs if the GPU runs out of memory
uv run train Mjlab-Stairs-Wonderduck --env.scene.num-envs 4096
```

Training starts from the published walking policy. Set
`WONDERDUCK_STAIRS_FROM_SCRATCH=1` to start from random weights instead. The
6,000-iteration default is a starting guess, not a measured requirement.

Watch `Curriculum/stair_levels/*/mean_step_mm`, the average step height the
robots currently train on. It should fall briefly, then climb. A penalty that
turns positive means a reward is broken.

## Evaluate and export

Each saved checkpoint also writes an ONNX policy into its run folder.

```bash
uv run python experiments/stairs/evaluate.py path/to/policy.onnx --heights 10 20 30 40
uv run python experiments/stairs/evaluate.py path/to/policy.onnx --heights 20 --tread 90
uv run python experiments/stairs/reach.py
```

Lower `--workers` if memory is short; each worker loads its own simulator.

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

Climbing down is not covered.
