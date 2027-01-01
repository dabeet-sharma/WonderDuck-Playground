# Balance beam policy

| | |
| --- | --- |
| Date | December 31, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/balance-beam/README.md#train) for the commands |
| Starting weights | Hiwonder's `walking.onnx` |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 3 hours 50 minutes, 3,682 updates, 90 million robot steps |
| Score | Walks a 1.4 m stretch of beam, stops and stands still: 100 of 100 on a 60 mm beam, 99 of 100 on 50 mm, 98 of 100 on 45 mm; 97 of 100 when lowered onto the 60 mm beam by hand |
| Trials | 100 per test, seeds 960000 to 960099, in simulation; repeated on seeds 970000 to 970099 with 100, 100 and 96 |
| Real robot | Not tried yet |

It takes the same 61 values and gives the same 14 joint targets as the walking policy. Ask
for 0.15 m/s to walk and for zero to stop. The sideways and turning commands have to tell
it where the beam is, see the
[write-up](../../experiments/balance-beam/README.md#how-it-knows-where-the-beam-is). Chosen
from four checkpoints on seeds 5000 to 5047, which are not part of the score.
