# Stair climbing policy

| | |
| --- | --- |
| Date | December 29, 2026 |
| Trained from | commit 91c7383; see the [write-up](../../experiments/stairs/README.md#train) for the commands |
| Starting weights | Hiwonder's published walking policy, `walking.onnx` |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 6,000 updates in about 5.3 hours, 590 million robot steps; this is update 3,000, after about 295 million |
| Score | 78 of 80 flights of six 40 mm steps climbed, and 80 of 80 at 30 mm |
| Trials | 40 for each of the two tread depths, 120 and 90 mm, seeds 20 to 59, in simulation |
| Real robot | Not tried yet |

It walks up straight flights of steps up to 40 mm high without seeing them: the
inputs and outputs are the same as the walking policy's. Someone has to steer it
toward the stairs. It cannot climb down, and stopping partway up has not been
tested.

Chosen from five checkpoints on seeds 0 to 19, which are not part of the score.
Later checkpoints fell more often on the tallest steps. The climb drives the leg
joints about three times as fast as the stock walk and close to the torque limit
of the servos; see the [write-up](../../experiments/stairs/README.md#checks-on-the-result).
