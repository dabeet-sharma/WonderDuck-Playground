# Running policy

| | |
| --- | --- |
| Date | December 27, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/running/README.md#train) for the commands |
| Starting weights | [microduck-running](https://huggingface.co/HannesVonEssen/microduck-running) by Hannes von Essen, Apache-2.0 |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 70 minutes, 1,500 updates, 37 million robot steps |
| Score | 1.09 m/s; 100 of 100 upright straight ahead, 100 when shoved, 100 turning, 99 stopping |
| Trials | 100 per test, seeds 700000 to 700099, in simulation |
| Real robot | Not tried yet |

Chosen from the last checkpoints on seeds 1000 to 1039, which are not part of the
score.
