# Cartwheel policy

| | |
| --- | --- |
| Date | December 31, 2026 (second version; the first was from December 27) |
| Trained from | the commit that adds this file; see the [write-up](../../experiments/cartwheel/README.md#train) for the commands |
| Starting weights | None; it first copies a motion found by a search |
| Hardware | 4-core cloud processor, no graphics card |
| Training | about 44 minutes, 950 updates, 23 million robot steps |
| Score | 100 of 100 landed; 100 with a weak battery, 98 with slippery feet |
| Trials | 100 per test, seeds 800000 to 800099, in simulation |
| Real robot | Not tried yet |

It runs for one second from a settled stand, with all commands at zero. Then
Hiwonder's standing policy takes over. Chosen from the last checkpoints on seeds
1000 to 1079, which are not part of the score.

`policy-left.onnx` is the same policy mirrored, for a cartwheel to the left: 100, 100
and 97 of 100 on the same robots. On 200 other robots this version landed 200 of 200 with
slippery feet, where the first version landed 185; see the
[write-up](../../experiments/cartwheel/README.md#results).
