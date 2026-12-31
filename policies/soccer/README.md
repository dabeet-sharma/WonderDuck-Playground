# Soccer policy

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | the commit before the one that adds this file, with `bash experiments/soccer/train_and_score.sh`; see the [write-up](../../experiments/soccer/README.md#train-the-learned-version) |
| Starting weights | Hiwonder's `walking.onnx` |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 3,000 updates in 2 hours 40 minutes with 4,096 robots, about 27,000 robot steps a second; this is update 750 |
| Score | 359 goals in 400 attempts (90%), 8.2 s to a goal in the middle attempt, 1 fall; the planner scores 307 (77%) in 15.4 s on the same starts |
| Trials | 400, seeds 30000 to 30399, in simulation; repeated on 400 more starts on another computer |
| Real robot | Not tried yet |

It takes the same 61 values and gives the same 14 joint targets as the walking
policy. The walking command carries the planner's steering, and the six
body-pose inputs carry the ball, as listed in the
[write-up](../../experiments/soccer/README.md#how-the-learned-version-works).
Hiwonder's robot program does not fill those six inputs yet, so this policy
can't run on the robot as it is. The planner version can.

Chosen from 13 checkpoints on seeds 20000 to 20099, which are not part of the
score.
