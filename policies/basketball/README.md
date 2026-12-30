# Basketball policies

`policy.onnx` balances on the ball. `down.onnx` gets the duck off it.

## Balancing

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

The network has memory. Feed the outputs `h_out` and `c_out` back in as `h_in`
and `c_in` at every step, 50 times a second, and start with zeros. Chosen from six
checkpoints on seeds 1000, 101, 202 and 303, which are not part of the score.

## Getting off

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/basketball/README.md#getting-on-and-off) for the commands |
| Starting weights | None; it first copies a motion found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | 10 minutes of search, then 100 updates in about 5 minutes |
| Score | 596 of 600 ended standing on the floor, with a body knock of 44 N in the middle trial and 130 N at worst; switching straight to the standing policy: 447 of 600, 99 N and 187 N |
| Trials | 600 random robots, seed 910000, in simulation, each from a moment recorded from the balance or steering policy |
| Real robot | Not tried yet |

Run it for 1.5 seconds straight after the balance or steering policy, then switch
to Hiwonder's standing policy. Input 48, the first command, is the time in seconds
since it took over; the other commands are zero. It has no memory. The duck dives
forward over the ball and slides to the floor, and the standing policy gets it up.
The body still hits the floor, so use a soft mat for first tries. Whether the
robot's own program can chain the policies like this is untested.
