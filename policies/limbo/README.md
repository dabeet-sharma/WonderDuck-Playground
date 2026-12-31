# Limbo policy

| | |
| --- | --- |
| Date | December 31, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/limbo/README.md#train) for the commands |
| Starting weights | Hiwonder's `walking.onnx` |
| Hardware | 4-core cloud processor, no graphics card |
| Training | 85 minutes in three runs, 811 updates, 20 million robot steps |
| Score | under a 14 cm bar without touching it and standing at the end in 100 of 100 tries; 98 when shoved, 99 with a weak battery, 85 on a slippery floor, where the rest drift too far to the side; 61 at 13.5 cm |
| Trials | 100 per test, seeds 1000000 to 1000099, in simulation |
| Real robot | Not tried yet |

It takes the same 61 values and gives the same 14 joint targets as the walking policy.
Input 55, the first body command, says how low to stay: (0.295 minus the height in
metres) times 5, and 0 to stand tall. Ask for up to 0.25 m/s forward, and for zero to
stop. It was chosen on seeds 5000 to 5031, which are not part of the score.
