# Pirouette policy

| | |
| --- | --- |
| Date | December 28, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/pirouette/README.md#train) for the commands |
| Starting weights | Hiwonder's standing policy |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 95 minutes, 2,200 updates, 54 million robot steps |
| Score | 100 of 100 ended standing and within 15° of the starting direction; 77 also turned 300° or more in one go on one foot |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs for 1.4 seconds from a settled stand. It needs a small program that counts the
turn, see the [write-up](../../experiments/pirouette/README.md#how-it-knows-where-to-stop).
Then Hiwonder's standing policy takes over. It also ended standing in 300 of 300 trials
with the skill cut short, running long and held for 10 seconds. Chosen from four
checkpoints on seeds 1000 to 1039, which are not part of the score.
