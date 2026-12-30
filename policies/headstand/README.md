# Headstand policy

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
holds the headstand until it is switched away. It does not come back down by
itself. The robot's fall protection is paused while it runs, and the head takes
a knock of about 35 to 50 N, so first tries need a soft mat and a hand ready to
catch it.

Chosen from three checkpoints on seeds 1000 to 1099 in the second simulator,
which are not part of the score. Later checkpoints scored a little higher in the
training simulator but sometimes tipped over onto their back in the second one.
