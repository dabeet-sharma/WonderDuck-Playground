# Long jump policy

| | |
| --- | --- |
| Date | December 28, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/long-jump/README.md#train) for the commands |
| Starting weights | None; it first copies the [running policy](../running/README.md) with a leap found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 145 minutes, 2,400 updates, 80 million robot steps |
| Score | 96 of 100 cleared a 14 cm gap, 100 of 100 a 10 cm gap, 85 of 100 an 18 cm gap |
| Trials | 100 per test, seeds 900000 to 900099, in simulation |
| Real robot | Not tried yet |

It takes over from the running policy 80 cm before the middle of the gap, for 72 policy
steps (1.44 seconds). Inputs 51, 52, 55 and 57 tell it about the gap; see `step_inputs` and
`gap_inputs` in [`task.py`](../../src/mjlab_microduck/wonderduck/longjump/task.py). Chosen from
the last checkpoints on seeds 1000 to 1059, which are not part of the score.
