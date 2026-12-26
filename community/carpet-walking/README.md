# Carpet walking

By [frankfeigit](https://github.com/frankfeigit/wonderduck-carpet-walk), at
commit [`f37c03b`](https://github.com/frankfeigit/wonderduck-carpet-walk/commit/f37c03b),
under [Apache-2.0](policy/LICENSE). The policy file is unchanged. The training
task differs from the original only in its opening comment. The comparison below
was made for this repository.

A walking policy for hard floors and thick carpet. It takes the same inputs as
Hiwonder's walking policy and is meant as a drop-in replacement for it.

## Results in simulation

20 walks per number, seeds 0 to 19, ten seconds each, at 0.12 to 0.22 m/s.
Numbers are walks that ended without a fall.

| Policy | Hard, forward | Hard, back | Thick carpet, forward | Thick, back | Deep carpet, forward | Deep, back |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Carpet v6** (this one) | 20 | 20 | **20** | **20** | **20** | **20** |
| Hiwonder's walking policy | 20 | 20 | 8 | 3 | 0 | 0 |
| [vplanes walk v3](https://huggingface.co/vplanes/wonderduck-policies) | 20 | 20 | 19 | 3 | 1 | 0 |
| [chrisluo5311 walk v1](https://huggingface.co/chrisluo5311/wonderduck-walk-v1) | 20 | 20 | 19 | 6 | 2 | 0 |

Staying up is not the same as walking. On thick carpet, forwards, Carpet v6
moved at 73% of the requested speed, and the other three made no progress even
when they stayed up. On deep carpet Carpet v6 reached 57% forwards and 75%
backwards. On the hard floor it reached 95%
forwards and 86% backwards.

The author's own tests found the same pattern, with one walk per condition.
Every trial is in [`eval/walkers.json`](eval/walkers.json).

**Limits.** The simulated carpet uses the same model the policy was trained on,
which favours it, and nobody has checked that model against a real carpet here.
The other three were not trained for carpet. A real carpet may
behave differently. This has not run on a robot for this repository; the author
mentions the robot's settings and safety, but gives no robot measurements.

## Run the comparison

No GPU is needed. Use fewer `--workers` if memory is short.

```bash
uv run python community/carpet-walking/evaluate.py
uv run python community/carpet-walking/evaluate.py --surfaces thick --policy path/to/your_walk.onnx
```

## Use it on the robot

The author's steps: in WonderDuck Studio (`http://<robot-ip>:8090`), open Model
Management, upload
[`wonderduck_carpet_v6_2250.onnx`](policy/wonderduck_carpet_v6_2250.onnx) to the
`walk` slot and apply it. Start on a clear, soft area with a hand nearby.

## Train it

Needs an NVIDIA GPU. The author stopped at iteration 2,250, after about 50
minutes on an RTX 5090.

```bash
uv run train Mjlab-Velocity-Carpet-V6-Wonderduck \
  --agent.max-iterations 2500 --agent.save-interval 250
```

The feet sink 3 to 14 mm while standing, the pile drags on them, and the short
heel tips the robot backwards. Foot height is measured from the sunken foot
rather than from the floor, and 30% of the robots still train on a hard floor.
The author's [write-up](https://github.com/frankfeigit/wonderduck-carpet-walk)
explains why the original policy falls backwards.
