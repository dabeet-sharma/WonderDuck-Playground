# Moonwalk policy

| | |
| --- | --- |
| Date | December 27, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/moonwalk/README.md#train) for the commands |
| Starting weights | Hiwonder's `walking.onnx`, which then copied a teacher trained here |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about an hour in all, 1,064 updates, 26 million robot steps, plus 7 minutes of searching |
| Score | 0.114 m/s backward, 62% of the way slid; upright in 100 of 100 runs, 90 of 100 when shoved |
| Trials | 100 per test, seeds 900000 to 900099, in simulation |
| Real robot | Not tried yet |

It takes the same 61 values and gives the same 14 joint targets as the walking
policy. Ask for 0.13 m/s backward to moonwalk and for zero to stop. It can't walk
forward. Chosen from the last two checkpoints on seeds 1000 to 1019, which are not
part of the score.
