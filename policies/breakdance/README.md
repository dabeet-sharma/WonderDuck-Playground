# Breakdance policy

| | |
| --- | --- |
| Date | December 31, 2026 (first version December 27) |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/breakdance/README.md#train) for the steps |
| Starting weights | None; it first copies a motion found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 58 minutes, 1,275 updates, 31 million robot steps |
| Score | 100 of 100 done, 3.9 windmills in the middle try; 99 with a weak battery, 96 on a slippery floor |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs for three seconds from a settled stand, with all commands at zero. Then
Hiwonder's standing policy takes over and gets up. Chosen from the last checkpoints on
seeds 1000 to 1059, which are not part of the score. It replaced the first version
after beating it on seeds 920000 to 920099: 3.8 windmills against 3.0, and 100 against
93 done on a slippery floor.
