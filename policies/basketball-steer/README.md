# Basketball steering policy

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | the commit "adding a queue script for the steering training"; see the [write-up](../../experiments/basketball/README.md#steering-stage) for the command |
| Starting weights | The [basketball policy](../basketball/README.md) of December 29, itself trained from [microduck-basketball](https://huggingface.co/HannesVonEssen/microduck-basketball) by Hannes von Essen (Apache-2.0) |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 4,000 updates in 3 hours 52 minutes with 4,096 robots; this is update 2,500 |
| Score | Moves at 46% of a forward, 46% of a sideways and 49% of a turning request on average; 91.8% of robots (2,821 of 3,072) still on the ball after 60 seconds, with pushes |
| Trials | 1,024 for each of the seeds 707, 808 and 909, in simulation |
| Real robot | Not tried yet |

It steers the ball at about half the requested speed. Requests in training went
up to 0.15 m/s forward, 0.10 m/s sideways and 0.5 rad/s of turning. On the same
test the balance policy stays up more often (94.3%) but ignores requests.
Someone has to place the robot on the ball and catch it.

**Not ready for a real duck:** in this project's second simulator the policy
falls off the ball after about a second, and the cause isn't known yet. See the
[write-up](../../experiments/basketball/README.md).

The network has memory. Feed the outputs `h_out` and `c_out` back in as `h_in`
and `c_in` at every step, 50 times a second, and start with zeros. Inputs,
outputs and joint order are the same as the balance policy's. Chosen from nine
checkpoints on seed 1000, which is not part of the score.
