# Jump rope policy

| | |
| --- | --- |
| Date | December 31, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/jump-rope/README.md#train) for the commands |
| Starting weights | None, it began by copying a hop found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 100 minutes, 2,257 updates, 55 million robot steps |
| Score | 100 of 100 did ten skips without a touch and ended standing |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs while the rope turns and for half a second after; Hiwonder's standing policy holds the
duck before and after. Five of its inputs are special, see
[`rope_inputs` and the constants above it](../../src/mjlab_microduck/wonderduck/jumprope/task.py):
input 48 is how far ahead of the rope's axis it stands (metres times 10), 55 and 57 the sine and
cosine of the rope's angle (0 at the bottom), 56 how far it has turned (radians), and 59 the rope's
speed (rad/s times 0.1). Chosen from five checkpoints on seeds 1000
to 1039, which are not part of the score.
