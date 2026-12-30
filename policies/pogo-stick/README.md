# Pogo stick policies

## `policy.onnx`: the bounce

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

## `still.onnx`: standing still on the stick

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/pogo-stick/README.md#train) for the commands |
| Starting weights | None |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 60 minutes in three rounds, 900 updates, 22 million robot steps |
| Score | 87 of 100 whole rides: standing, 20 seconds of bouncing, stopping and standing for 10 seconds; 74 when shoved, 90 with a weak battery, 46 on a slippery floor, 62 with a late motion sensor (62 of 140 when repeated on other robots) |
| Trials | 100 per test, seeds 810000 to 810099, in simulation |
| Real robot | Not tried yet |

It holds the duck still on the stick before the bounce and after it, with all commands at zero. Switch from the bounce to
it only at a moment when the duck feels upright within 3°. Of the 13 lost rides, 5 fell or wandered off while bouncing and
8 tipped over at the stop. Chosen from four training rounds on seeds 2000 to 2059, which are not part of the score.
