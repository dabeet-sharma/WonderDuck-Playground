# Getting mad when picked up

Pick the WonderDuck up and it snaps its beak, shouts, shakes its head and kicks.
Put it back on its feet and it stops and stands. If you hold it for more than
ten seconds it stops kicking and sulks, with a complaint every few seconds.

**Status:** works in simulation. It has not run on a real robot.

[Watch the video](media/picked-up.mp4). The duck sounds in it are Hiwonder's,
from `assets/prompt-sounds` in
[Hiwonder/wonderduck](https://github.com/Hiwonder/wonderduck).

## How it works

- **Noticing.** The robot has no sensors in its feet. Its servos sag a little
  under load, so the gap between where a leg was told to be and where it is
  shows whether that leg is carrying weight. Small linear models, one each for
  standing, walking and kicking, combine this with joint speeds and the gyro.
- **Kicking.** The motion is written by hand, not trained: a duck that is held
  has no balance to learn. It is exported as two ONNX skills that the robot's
  own software can run. Both contain Hiwonder's standing policy as a landing
  reflex: when the knees feel weight, that policy takes the legs for at least
  0.4 s and for as long as the weight stays.
- **Starting safely.** If the duck was standing, it kicks at once. If it was
  walking, a mistaken tantrum would trip it, so it uses the careful skill: 0.2 s
  of the standing policy, which stops a walk on the floor, then 0.3 s of holding
  still, and kicks only if the knees carry nothing by then.
- **Mood.** [`reaction.py`](../../src/mjlab_microduck/wonderduck/picked_up/reaction.py)
  reads the robot's state 50 times a second and sends the sounds, beak and skill
  commands. It needs only Python's standard library and changes none of the
  robot's own software. If it crashes, the kicking ends about a second later.

## Results in simulation

None of the seeds below was used for training or tuning. Each trial changes the
servo strength, voltage, mass, friction, sensor noise, delays and the way the
person holds, tilts and lowers the robot.

### Ordinary pick-ups

200 pick-ups (seeds 700000 to 700199) and 100 trials in which nobody lifts the
robot (seeds 700200 to 700299). 78 pick-ups interrupt a walk, and 44 are by the
head.

| Measure | With the tantrum | Detecting only |
| --- | --- | --- |
| Pick-ups noticed | 199 of 200 | 199 of 200 |
| Time to notice | median 0.58 s, 95% within 0.93 s | the same |
| Time to the first kick | median 1.04 s, 95% within 1.65 s | |
| Share of the time in the air spent kicking | 68% on average (74% from standing, 59% from walking) | |
| Calm again after landing | 200 of 200, median 0.28 s, worst 2.04 s | |
| Never tipped over when put down | 196 of 200 | 198 of 200 |
| Standing at the end | 200 of 200 | 200 of 200 |
| False alarms while on the floor | 0 in 16.7 minutes of standing, walking and being pushed | |

The pick-up it missed was by the head in the middle of a walk; it got mad only
as it was being lowered. Most of the time in the air without kicks is the first
second, when it notices and shouts before it kicks. In 7 of the 200 pick-ups,
all from a walk, it kicked for less than a third of the time.

### Unusual starts and endings

100 trials of each (seeds from 800000), run by
[`safety.py`](../../src/mjlab_microduck/wonderduck/picked_up/safety.py).

| What happens | Tipped over | Standing at the end |
| --- | --- | --- |
| The detector wrongly says "lifted" for 0.6 to 2.5 s while the duck is on the floor | 8 of 100 (7 of the 46 that were walking) | 95 of 100 |
| The detector says "lifted" all the time on the floor | 0 of 100 | 100 of 100 |
| Held for 11 to 15 s, so the tantrum turns into sulking | 0 of 100 | 100 of 100 |
| The reaction program dies in mid-air | 1 of 100 | 100 of 100 |
| The reaction program starts while the duck is already held | 1 of 100 | 100 of 100 |

The first row is the reason for the careful skill. Without it, on the same
trials, the duck tipped over in 19 of 100 (18 of the 46 that were walking). The
price is paid by pick-ups from a walk: the first kick comes about 0.3 s later,
and they kick for 59% of the time in the air instead of 65%.

A repeat on other robots (seeds from 910000) agreed: all 200 pick-ups were
noticed and ended standing, none tipped over, and there were no false alarms.
Mistaken tantrums tipped over 4 of 100. One duck in 100 also tipped over when
the detector said "lifted" all the time, which did not happen above.

Full results: [with the reaction](eval/with_reaction.json),
[without it](eval/no_reaction.json) and [unusual cases](eval/safety.json).

## Run it in simulation

No GPU is needed.

```bash
uv run python -m mjlab_microduck.wonderduck.picked_up.train_detector
uv run python -m mjlab_microduck.wonderduck.picked_up.evaluate --seed 700000 \
  --output experiments/picked-up/eval/with_reaction.json
uv run python -m mjlab_microduck.wonderduck.picked_up.evaluate --seed 700000 --floor 0 \
  --no-reaction --output experiments/picked-up/eval/no_reaction.json
uv run python -m mjlab_microduck.wonderduck.picked_up.safety \
  --output experiments/picked-up/eval/safety.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.picked_up.record picked-up.mp4
uv run --with pytest pytest -q tests/test_picked_up.py
```

The first takes about six minutes on four CPU cores, the next three about three,
two and five.

## Try it on the robot

Export the two kicking skills, then copy the `skills` folder, `reaction.py` and
`detector.json` from `src/mjlab_microduck/wonderduck/picked_up/` into one folder
on the robot:

```bash
uv run python -m mjlab_microduck.wonderduck.picked_up.tantrum skills
```

On the robot, as a user in the `robot` group:

1. `python3 reaction.py --dry-run` only prints what it senses. Let the duck
   stand and walk, then lift it. It should read `ground` and then `LIFTED`. If
   it does not, stop here: the detector needs adjusting to the real servos.
2. `python3 reaction.py --no-kicks` adds the sounds and the beak.
3. `python3 reaction.py --install skills` registers the kicking, once.
4. `python3 reaction.py` runs everything. Hold the duck by its body, keep
   fingers away from the legs, and stay close to a soft surface at first.

## Limits

- The step most likely to need work is noticing. It depends on how far real
  servos sag, which the simulation only approximates. The careful skill's own
  check of the knees depends on the same thing.
- A mistaken tantrum can still trip a duck that walks, in about one of seven
  such mistakes in simulation. There were no such mistakes in the 16.7 minutes
  above, but a real robot may make more.
- It stays quiet while a gamepad or the web page controls the robot, because
  the robot's software gives those priority.
- Tilted past about 60°, the robot goes limp and the tantrum stops. This is the
  robot's own safety behaviour.
