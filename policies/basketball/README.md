# Basketball policy

| | |
| --- | --- |
| Date | December 29, 2026 |
| Trained from | commit 6707db0; see the [write-up](../../experiments/basketball/README.md#train) for the commands |
| Starting weights | [microduck-basketball](https://huggingface.co/HannesVonEssen/microduck-basketball) by Hannes von Essen (Apache-2.0) |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 8,000 updates in about 8 hours, 786 million robot steps; this is update 4,000, after about 393 million |
| Score | 95.9% of robots (2,945 of 3,072) still on the ball after 60 seconds, with pushes |
| Trials | 1,024 for each of the seeds 404, 505 and 606, in simulation |
| Real robot | Not tried yet |

It balances but cannot be steered: it spins and mostly ignores speed commands.
The [steering policy](../basketball-steer/README.md) follows them and falls a
little more often. Someone has to place the robot on the ball.

**Not ready for a real duck:** in this project's second simulator the policy
falls off the ball after about a second, and the cause isn't known yet. See the
[write-up](../../experiments/basketball/README.md).

The network has memory. Feed the outputs `h_out` and `c_out` back in as `h_in`
and `c_in` at every step, 50 times a second, and start with zeros. Chosen from six
checkpoints on seeds 1000, 101, 202 and 303, which are not part of the score.
