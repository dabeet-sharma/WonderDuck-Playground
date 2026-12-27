# Breakdance

The WonderDuck throws itself down over its head and goes round in windmills: rolling
over its back, side and chest while it spins on the spot, with its legs in the air.
Three windmills in three seconds, then it gets up.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the windmills at real speed, then three times slower](media/breakdance.mp4)

## Results

100 random robots per test, seeds 800000 to 800099. A try counts as done when the duck
went round at least once and stands still and upright at the end.

| | Normal | Weak battery (6.6 V) | Slippery floor |
| --- | ---: | ---: | ---: |
| Done | **100 of 100** | 100 of 100 | 94 of 100 |
| Ended standing | 100 | 100 | 98 |
| Two windmills or more | 100 | 99 | 49 |
| Windmills, middle try | **3.0** | 2.6 | 2.0 |
| Windmills, worst try | 2.4 | 1.6 | 0.7 |
| Hardest hit on the head or body, middle try | 62 N | 63 N | 68 N |
| Moved, middle try | 31 cm | 19 cm | 45 cm |

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight and starting tilt. The grip of the plastic shell is
random too (friction 0.3 to 1.2). On the slippery floor it is 0.2, below anything the
policy trained on, and the feet get 0.4. The test runs in the repository's replay
simulator, not in the one used for training. All trials are in
[`eval/breakdance.json`](eval/breakdance.json).

## What counts as a windmill

The duck has to do two things at once: turn on the spot, seen from above, and roll
over its back, side and chest. The score is the smaller of the two. A spin on the back
scores nothing, and neither does rolling along like a log. Turning only counts while
no foot touches the floor. The code is in
[`measure.py`](../../src/mjlab_microduck/wonderduck/breakdance/measure.py).

## Why a windmill and not a head spin

Both were tried with a short search. This was a quick comparison, not proof of what
the robot can do:

| Move | Furthest turn found |
| --- | --- |
| Head spin | about 270°, after two searches of 2 to 4 minutes |
| Windmill | about 340° after 4 minutes, and still improving |

## Getting up

The windmill policy does not get up by itself. Hiwonder's standing policy does that:
dropped in 800 random positions, it got up from 99.5% of them. In the tests above it is
in charge before and after the windmills.

## On the real robot

Not tried.

- **Hard knocks.** The head and body take 62 N in the middle try and up to 99 N with a
  normal battery and floor. That is 8 to 13 times the robot's weight, and close to the
  [front flip](../front-flip/README.md). Start on a soft mat and check the head, neck
  and hips after every try.
- **Scratches.** The shell slides and rolls on the floor the whole time. Use a smooth,
  clean mat, and tape over the edges you care about.
- **Set-up.** The policy takes the usual 61 values and gives 14 joint targets. It runs
  for exactly three seconds with all commands at zero, starting from a settled stand,
  and then Hiwonder's standing policy takes over. It needs its own skill entry in the
  robot's software with a duration of 3.0 seconds, and the protection that lets go of
  the motors in a fall must stay out of the way. None of that has been tested.
- **Space.** Keep a metre free all round.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.breakdance.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.breakdance.video windmill.mp4 --slow 3
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train)
made for running, which needs `gcc` and has only been run on Linux.

```bash
uv run python -m mjlab_microduck.wonderduck.breakdance.train runs/breakdance --minutes 20 --partway .5
```

This starts from the two-windmill motion in
[`motion.json`](../../src/mjlab_microduck/wonderduck/breakdance/motion.json). The network
copies it, then learns by trial and error to make it work on all robots, and to go
round faster.

The motion was made in steps, because one search did not get past the first windmill:

1. An 8-minute search for a motion of 2.4 seconds found one windmill.
2. 19 minutes of training on that motion reached 1.3 windmills. Then the duck got stuck
   on its front.
3. A second search of 7 minutes kept the first 1.5 seconds of that policy and found a way
   on from there: two windmills in 3 seconds.
4. 20 more minutes of training, starting from the policy of step 2, gave the released
   policy.

The motion on its own is touchy: played back with changes of a fraction of a degree, it
goes round anywhere between half a turn and two turns. The trained policy watches what
the duck does and corrects, which is what makes it dependable.

The commands for the searches are in
[`search.py`](../../src/mjlab_microduck/wonderduck/breakdance/search.py). The single
command above has not been run from start to finish without the earlier policy, so
expect a similar windmill, not the same one.
