# Roller skating policy

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | the commit "adding a skating policy to start from and the script that trains it further on a GPU"; see the [write-up](../../experiments/skating/README.md#train) for the commands |
| Starting weights | [`experiments/skating/start.npz`](../../experiments/skating/start.npz), trained here in 14 minutes on a 4-core processor by copying the written skating program |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 4,000 updates in 3 hours, 393 million robot steps; this is the last update |
| Score | 160 of 160 ducks finished a two-lap race of four, none fell; alone it skates at 0.97 m/s and stayed up in 100 of 100 straight runs and 100 of 100 runs with turns |
| Trials | 40 races on seeds 5000 to 5039, 100 runs per skating test on seeds 5000 to 5099, in simulation |
| Real robot | Not tried yet; the skates are not built |

It has the inputs and outputs of the walking policy. The forward speed command goes up to 0.9 m/s and the turn rate up
to 1.2 rad/s; the sideways command is not used. In training, fast turns were only asked for at lower speeds. The race
program asks for both at once, and the scores above include that.

The duck has to stand on the skates, on a hard, smooth floor. It can stop from full speed, but it has no brakes, so
first tries need a soft surround and a hand ready to catch it.

Chosen from five checkpoints on seeds 1000 to 1039 and 2000 to 2039, which are not part of the score, in the second
simulator. Two earlier checkpoints often fell there when told to stop at full speed. This one stayed up in 120 of 120
stops on seeds 3000 to 3119.
