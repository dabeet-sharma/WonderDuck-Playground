# Stair climbing policies

`policy.onnx` climbs. `updown.onnx` climbs and also walks back down.

## policy.onnx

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
toward the stairs. It falls on most tries at walking down steps of 30 mm or more, and stopping
partway up has not been tested.

Chosen from five checkpoints on seeds 0 to 19, which are not part of the score.
Later checkpoints fell more often on the tallest steps. The climb drives the leg
joints about three times as fast as the stock walk and close to the torque limit
of the servos; see the [write-up](../../experiments/stairs/README.md#checks-on-the-result).

## updown.onnx

| | |
| --- | --- |
| Date | December 31, 2026 |
| Trained from | the commit that adds the task `Mjlab-StairsUpDown-Wonderduck`; see the [write-up](../../experiments/stairs/README.md#climbing-down) for the commands |
| Starting weights | `policy.onnx` above |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 4,000 updates in 4 hours, 393 million robot steps; this is the last update |
| Score | Down: 80 of 80 flights of six 40 mm steps, and 80 of 80 at 30 mm. Up: 73 of 80 at 40 mm, 80 of 80 at 30 mm. Each trial ends with two seconds of standing still |
| Trials | 40 for each direction and each of the two tread depths, 120 and 90 mm, seeds 20 to 59, in simulation |
| Real robot | Not tried yet |

Same inputs and outputs as `policy.onnx`. It walks the way it is told to, so to
come down, turn the duck to face down the stairs and command forward speed; with
no speed command it stands still. On the same trials `policy.onnx` walked down 6
of 80 flights of 40 mm steps and climbed 78 of 80, so use `policy.onnx` when the
duck only has to go up tall steps. Chosen from six checkpoints on seeds 0 to 19,
which are not part of the score. Stopping partway and turning round on the stairs
have not been tested.
