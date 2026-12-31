# Moonwalk policy

| | |
| --- | --- |
| Date | December 31, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/moonwalk/README.md#train) for the commands |
| Starting weights | Hiwonder's `walking.onnx`, which then copied a teacher trained here |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about an hour and a half in all, 1,474 updates, 36 million robot steps, plus 7 minutes of searching |
| Score | 0.108 m/s backward, 73% of the way slid; upright in 100 of 100 runs, 98 of 100 when shoved; 100 of 100 start from and end in a stand |
| Trials | 100 per test, seeds 900000 to 900099, in simulation |
| Real robot | Not tried yet |

It takes the same 61 values and gives the same 14 joint targets as the walking
policy. Ask for 0.13 m/s backward to moonwalk and for zero to stop. It can't walk
forward. It replaced the first policy after beating it on seeds 1000 to 1029, which are not
part of the score.
