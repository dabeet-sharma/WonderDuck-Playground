# Pirouette

The WonderDuck pushes off with its right foot, spins once to the left on its left foot
in about half a second, puts the right foot down and stops facing the way it started.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the pirouette at real speed, then five times slower](media/pirouette.mp4)

## Results

100 random robots per test, seeds 800000 to 800099.

| | Normal | Weak battery (6.6 V) | Slippery feet (friction 0.4) |
| --- | ---: | ---: | ---: |
| Ended standing | **100 of 100** | 100 | 100 |
| Ended within 15° of where it faced | **100 of 100** | 100 | 98 |
| Also turned at least 300° in one go on one foot | 77 | 58 | 0 |
| Turned in one go on one foot | 319° | 304° | 180° |
| Missed the starting direction by | 3° | 3° | 4° |
| Time to turn round | 0.54 s | 0.68 s | 1.08 s |
| Moved | 5 cm | 7 cm | 8 cm |

The last four rows are the middle result. The rest of the turn is the push-off, with
both feet on the floor, and the last bit after the right foot is back down. In the
tries under 300° the right foot came down early and the duck finished the turn with a
small step. On a slippery floor it always needs that step.

"On one foot" means that nothing but the left foot touches the floor. In the middle try
the left foot also hops for 0.04 seconds; turning during a hop is not counted.

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test), motor
delay, floor grip, weight and starting tilt, and a gyro that is up to 2% off. The test
runs in the repository's replay simulator, not in the one used for training. All trials
are in [`eval/pirouette.json`](eval/pirouette.json).

## Starting and ending safely

The duck starts from a settled stand and Hiwonder's standing policy takes it back, so it
should never be left in a pose it can't hold. Three more tests check that, each on the same
100 robots:

| | Ended standing | Limp reflex stayed quiet |
| --- | ---: | ---: |
| Skill ended 0.1 s early | 100 of 100 | 100 |
| Skill ended 0.1 s late | 100 of 100 | 100 |
| Still standing after 10 s instead of 4 | 100 of 100 | 100 |

The limp reflex is the robot's own protection that lets the motors go slack when it seems
to be falling. The robot switches it off while a skill runs and on again afterwards. It
stayed quiet in all 600 trials on this page.

## How it knows where to stop

A duck can't feel which way it faces, and its network has no memory. So a small program
(`Compass` in [`task.py`](../../src/mjlab_microduck/wonderduck/pirouette/task.py)) adds up
the turn from the gyro, 50 times a second. The network gets two extra numbers: how far
there is still to go, and how much time has passed. They sit where the walking policy
gets its turning and forward speed commands.

## On the real robot

Not tried.

- **It needs the small counting program**, so the policy alone is not enough. It runs for
  1.4 seconds, with Hiwonder's standing policy before and after. That set-up has not been
  tested on the robot.
- **Floor grip matters most.** The normal simulator lets a foot twist on the spot without
  any resistance. Training and test here add some (torsional friction of 5 mm, MuJoCo's
  standard value). The real value for the duck's feet is unknown. Try a smooth, hard floor
  first, not carpet.
- **Space.** Keep half a metre free all round, and be ready to catch it.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.pirouette.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.pirouette.video pirouette.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
uv run python -m mjlab_microduck.wonderduck.pirouette.train runs/pirouette --minutes 75
uv run python -m mjlab_microduck.wonderduck.pirouette.train runs/polish \
  --start runs/pirouette/model_XXXXX.pt --minutes 10 --std 0.14 --entropy 0 \
  --variety 0.85 --furthest-goal 360
```

1. It starts from Hiwonder's standing policy, which already keeps its balance, and turns
   30 degrees at most. The turns grow to a full circle while at least half of the tries
   succeed. After that the robots start to differ more.
2. The second command makes it steadier on very different robots.

Two things went wrong on the way. Copying a full spin found by a search, as for the
[cartwheel](../cartwheel/README.md), turned well but nearly always fell over. And when all
turning on one foot was paid, the duck pushed off three times; now only the first
unbroken spin counts.

Training on for 35 more minutes with extra weak batteries (down to 6.4 V) and slippery
floors (friction down to 0.33) for a third of the robots did not help. On 40 other robots
it did a full pirouette 14 times instead of 32, 11 instead of 25 with a weak battery, and
still none on slippery feet, where the push-off has too little grip to carry it round in
one go. That change is not kept in the code. The released policy is still the one from December 28.

The released policy took about 95 minutes, in stages, while the rewards were still being
changed. The commands above run the final version, but have not been run from start to
finish, so expect a similar pirouette, not the same one.
