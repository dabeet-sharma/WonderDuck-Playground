# Skateboard policy

**Unfinished:** it pushes off and rides, but when it brakes it usually drops onto a leg
beside the board. It also doesn't follow the turn it is asked for. It is set aside for now, with
more training planned for later.

| | |
| --- | --- |
| Date | January 1, 2027 |
| Trained from | commit 809c7e8; see the [write-up](../../experiments/skateboard/README.md#train-the-policy) for the commands |
| Starting weights | `experiments/skateboard/start.npz`, practised on a CPU. It descends from Hiwonder's published walking policy by way of this project's stair policy |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | Stopped at round 4,152 of 5,000; this is round 2,500, after about 4.7 hours and 246 million robot steps |
| Score | 80 of 100 rides reached at least half the requested speed from a standstill; 24 of 100 never fell; 3 of 100 were good from start to finish |
| Trials | 100 ordinary rides, seeds 620000 to 620099, in a simulator it was not trained in |
| Real robot | Not tried yet, and the [board](../../hardware/skateboard/README.md) has not been built |

A person puts the duck on the board, sideways with its left foot in front. The policy
takes the same 61 numbers as the walking policy, with two differences: the speed along the
board goes in the sideways command, positive to the duck's left, and the first two head
commands carry a beat for the pushes. `command()` in
[`session.py`](../../src/mjlab_microduck/wonderduck/skateboard/session.py) fills in the
commands. It rides up to 0.4 m/s to either side. With no speed asked for, it should brake
and hold still, but 47 of 100 rides end there, nearly always because a leg touches the
floor, which the test counts as a fall. On a slippery floor it hardly gets going (23 of
100). Read the [safety notes](../../experiments/skateboard/README.md#before-trying-it-on-the-robot)
first.

Chosen from seven checkpoints on seeds 610000 to 610039, which are not part of the score.
Later ones rode worse.
