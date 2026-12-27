# Breakdance policy

| | |
| --- | --- |
| Date | December 27, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/breakdance/README.md#train) for the steps |
| Starting weights | None; it first copies a motion found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 39 minutes, 775 updates, 19 million robot steps |
| Score | 100 of 100 done, 3.0 windmills in the middle try; 100 with a weak battery, 94 on a slippery floor |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs for three seconds from a settled stand, with all commands at zero. Then
Hiwonder's standing policy takes over and gets up. Chosen from the last checkpoints on
seeds 1000 to 1039, which are not part of the score.
