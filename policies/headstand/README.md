# Headstand policies

`policy.onnx` gets the duck onto its head and holds it. `down.onnx` brings it back
down.

## Getting up and holding

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | commit c0ada93, which is 5050ab7 on main; see the [write-up](../../experiments/headstand/README.md#train) for the commands |
| Starting weights | None, learned from scratch |
| Hardware | RTX 3080 Ti, 12 GB |
| Training | 10,000 updates in 8 hours, 983 million robot steps; this is update 5,000, after about 492 million |
| Score | 100 of 100 got onto the head from standing and held it for 20 seconds; the same with a weak battery, on a slippery floor and when shoved |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It fits the headstand slot that is already in Hiwonder's robot program, and
holds the headstand until it is switched away. To come down, switch to
`down.onnx`. The robot's fall protection is paused while it runs, and the head takes
a knock of about 35 to 50 N, so first tries need a soft mat and a hand ready to
catch it.

Chosen from three checkpoints on seeds 1000 to 1099 in the second simulator,
which are not part of the score. Later checkpoints scored a little higher in the
training simulator but sometimes tipped over onto their back in the second one.

## Coming down

| | |
| --- | --- |
| Date | December 30, 2026 |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/headstand/README.md#coming-back-down) for the commands |
| Starting weights | None, learned from scratch |
| Hardware | 4-core cloud processor, no graphics card |
| Training | 55 minutes; the file is from update 700 of 1,061 |
| Score | 100 of 100 came back down over the front, the way they went up, and ended standing, with a hardest knock of 13 N in the middle trial and 19 N at worst; 100 of 100 too with a weak battery and on a slippery floor |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

Run it for 1.5 seconds with all commands at zero, straight after the headstand
policy, then switch to Hiwonder's standing policy. It tips the duck back
over its front into a deep crouch on its feet; the standing policy straightens it up. Without it, the
duck topples with a knock of about 39 N, and up to 72 N. Whether the robot's own
program can chain the three policies like this is untested.
