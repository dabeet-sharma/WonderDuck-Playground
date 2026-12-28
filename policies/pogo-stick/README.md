# Pogo stick policy

| | |
| --- | --- |
| Date | December 28, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/pogo-stick/README.md#train) for the commands |
| Starting weights | None; it first copies a bounce found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 2.5 hours, 2,000 updates, 49 million robot steps |
| Score | 96 of 100 bounced for 20 seconds; 95 when shoved, 92 with a weak battery, 62 on a slippery floor, 66 with a late motion sensor |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs with all commands at zero, on the [pogo stick](../../hardware/pogo-stick/README.md) it was trained with. Chosen from
the last checkpoints on seeds 1000 to 1059, which are not part of the score.
