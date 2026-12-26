# Getting mad when picked up

Pick the WonderDuck up and it snaps its beak, shouts, shakes its head and kicks.
Put it back on its feet and it stops and stands. If you hold it for more than
ten seconds it stops kicking and sulks, with a complaint every few seconds.

**Everything here was measured in simulation. It has not run on a real robot.**

[Watch the video](media/picked-up.mp4). The duck sounds in it are Hiwonder's,
from `assets/prompt-sounds` in
[Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck).

## How it works

- **Noticing.** The robot has no sensors in its feet. Its servos sag a little
  under load, so the gap between where a leg was told to be and where it is
  shows whether that leg is carrying weight. Small linear models, one each for
  standing, walking and kicking, combine this with joint speeds and the gyro.
- **Kicking.** The motion is written by hand, not trained: a duck that is held
  has no balance to learn. It is exported as an ONNX skill that the robot's own
  software can run. It contains Hiwonder's standing policy as a landing reflex.
  When the knees feel weight, that policy takes the legs for at least 0.4 s and
  for as long as the weight stays.
- **Mood.** [`reaction.py`](../../src/mjlab_microduck/wonderduck/picked_up/reaction.py)
  reads the robot's state 50 times a second and sends the sounds, beak and skill
  commands. It needs only Python's standard library and changes none of the
  robot's own software. If it crashes, the kicking ends about a second later.

## Results in simulation

200 pick-ups (seeds 300000 to 300199) and 100 trials in which nobody lifts the
robot (seeds 300200 to 300299). None of these seeds was used for training or
tuning. Each trial changes the servo strength, voltage, mass, friction, sensor
noise, delays and the way the person holds, tilts and lowers the robot. 87
pick-ups interrupt a walk, and 47 are by the head.

| Measure | With the tantrum | Detecting only |
| --- | --- | --- |
| Pick-ups noticed | 200 of 200 | 200 of 200 |
| Time to notice | median 0.58 s, 95% within 0.90 s, worst 1.36 s | the same |
| Time to the first kick | median 1.00 s, 95% within 1.32 s | |
| Share of the time in the air spent kicking | 69% on average | |
| Calm again after landing | 200 of 200, median 0.26 s, worst 0.66 s | |
| Never tipped over when put down | 198 of 200 | 199 of 200 |
| Standing at the end | 200 of 200 | 200 of 200 |
| False alarms while on the floor | 0 in 16.7 minutes of standing, walking and being pushed | |

Most of the time in the air without kicks is the first second, when it notices
and shouts before it kicks. In 3 of the 200 pick-ups it kicked for less than a
third of the time, because it wrongly decided for a while that it had been put
down. A difference of one fall in 200 is too small to say whether the
tantrum makes landings less safe.

Full results: [with the reaction](eval/with_reaction.json) and
[without it](eval/no_reaction.json).

## Run it in simulation

No GPU is needed.

```bash
uv run python -m mjlab_microduck.wonderduck.picked_up.train_detector
uv run python -m mjlab_microduck.wonderduck.picked_up.evaluate --seed 300000 \
  --output experiments/picked-up/eval/with_reaction.json
uv run python -m mjlab_microduck.wonderduck.picked_up.evaluate --seed 300000 --floor 0 \
  --no-reaction --output experiments/picked-up/eval/no_reaction.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.picked_up.record picked-up.mp4
uv run --with pytest pytest -q tests/test_picked_up.py
```

The first two take about eight and three minutes on four CPU cores.

## Try it on the robot

Export the kicking skill, then copy it, `reaction.py` and `detector.json` from
`src/mjlab_microduck/wonderduck/picked_up/` into one folder on the robot:

```bash
uv run python -m mjlab_microduck.wonderduck.picked_up.tantrum tantrum.onnx
```

On the robot, as a user in the `robot` group:

1. `python3 reaction.py --dry-run` only prints what it senses. Let the duck
   stand and walk, then lift it. It should read `ground` and then `LIFTED`. If
   it does not, stop here: the detector needs adjusting to the real servos.
2. `python3 reaction.py --no-kicks` adds the sounds and the beak.
3. `python3 reaction.py --install tantrum.onnx` registers the kicking, once.
4. `python3 reaction.py` runs everything. Hold the duck by its body, keep
   fingers away from the legs, and stay close to a soft surface at first.

## Limits

- The step most likely to need work is noticing. It depends on how far real
  servos sag, which the simulation only approximates.
- It stays quiet while a gamepad or the web page controls the robot, because
  the robot's software gives those priority.
- Tilted past about 60°, the robot goes limp and the tantrum stops. This is the
  robot's own safety behaviour.
