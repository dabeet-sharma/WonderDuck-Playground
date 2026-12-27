# Front flip policy

| | |
| --- | --- |
| Date | December 27, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/front-flip/README.md#train) for the commands |
| Starting weights | None; it first copies a take-off found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 85 minutes, 1,700 updates, 42 million robot steps |
| Score | 100 of 100 landed; 99 with a weak battery, 99 with slippery feet |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs for one second from a settled stand, with all commands at zero. Then
Hiwonder's standing policy takes over. Chosen from the last checkpoints on seeds
1000 to 1039, which are not part of the score.
