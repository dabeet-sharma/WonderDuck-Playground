# Breakdance

The WonderDuck throws itself down over its head and goes round in windmills: rolling
over its back, side and chest while it spins on the spot, with its legs in the air.
Nearly four windmills in three seconds, then it gets up.

**Status:** trained, and works in simulation. It has not run on a real robot.

[Video: the windmills at real speed, then three times slower](media/breakdance.mp4)

## Results

100 random robots per test, seeds 800000 to 800099. A try counts as done when the duck
went round at least once and stands still and upright three seconds after the skill.

| | Normal | Weak battery (6.6 V) | Slippery floor |
| --- | ---: | ---: | ---: |
| Done | **100 of 100** | 99 of 100 | 96 of 100 |
| Ended standing | 100 | 99 | 96 |
| Two windmills or more | 100 | 100 | 96 |
| Windmills, middle try | **3.9** | 3.2 | 2.5 |
| Windmills, worst try | 2.8 | 2.5 | 1.7 |
| Hardest hit on the head or body, middle try | 58 N | 59 N | 68 N |
| Hardest hit, worst try | 72 N | 76 N | 79 N |
| Moved, middle try | 26 cm | 26 cm | 22 cm |

Each robot has its own battery voltage (7.0 to 8.2 V in the first and last test),
motor delay, floor grip, weight and starting tilt. The grip of the plastic shell is
random too (friction 0.3 to 1.2). On the slippery floor it is 0.2 and the feet get 0.4.
The test runs in the repository's replay simulator, not in the one used for training.
All trials are in [`eval/breakdance.json`](eval/breakdance.json).

Of the five ducks above that were not standing in time, four were up a few seconds
later. One on the slippery floor stayed down. Getting up takes longer on the slippery
floor: in another 30 tries, 2 needed more than the three seconds.

### From standing to standing

The skill starts from a settled stand, and Hiwonder's standing policy gets the duck up
afterwards. Three more tests look at that hand-over:

| | Ended standing | Limp reflex stayed quiet |
| --- | ---: | ---: |
| Normal | 100 of 100 | 100 |
| Skill ended 0.1 s early | 100 | 100 |
| Skill ended 0.1 s late | 98 | 100 |
| Checked again 10 s after the start | 100 | 100 |

The two that were not standing in time after a late ending were up a few seconds later.

The limp reflex is the robot's own protection that lets the motors go slack when it
seems to be falling. The test follows the rule in Hiwonder's robot software
(`duck-control/src/fall.rs` and `robotd/src/main.rs`, commit ef02deb): the reflex is off
during a skill, stays off until the duck has stood upright and quiet for a second, and
never trips on a duck that already lies on the floor. So it does not get in the way of
getting up. This matters: with a reflex that is always ready, which `--strict` tests,
it tripped in 76 of 100 tries and only 40 ducks got up in time.

### Against the first version

Both on 100 other robots per test, seeds 920000 to 920099:

| | First version | This version |
| --- | ---: | ---: |
| Windmills, middle try | 3.0 | **3.8** |
| Ended standing: normal, weak battery, slippery | 99, 100, 99 | 99, 98, 100 |
| Done on the slippery floor | 93 | **100** |
| Two windmills or more on the slippery floor | 44 | **98** |
| Hardest hit, worst normal try | 92 N | **69 N** |

The first version never practised on a shell as slippery as in the test. This one did:
its training floors go down to friction 0.15.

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

- **Hard knocks.** The head and body take 58 N in the middle try and up to 72 N with a
  normal battery and floor. That is 8 to 9 times the robot's weight, a little less than
  the [front flip](../front-flip/README.md). Start on a soft mat and check the head, neck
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
4. 20 more minutes of training, starting from the policy of step 2, gave the first
   released policy.
5. 19 more minutes with slippery floors added (shell friction from 0.15 instead of 0.3)
   gave the current one:

   ```bash
   uv run python -m mjlab_microduck.wonderduck.breakdance.train runs/slippery \
     --start runs/breakdance/model_XXXXX.pt --minutes 22 --follow 0 --partway .3 \
     --std .2 --floor-cost 1.5
   ```

The motion on its own is touchy: played back with changes of a fraction of a degree, it
goes round anywhere between half a turn and two turns. The trained policy watches what
the duck does and corrects, which is what makes it dependable.

The commands for the searches are in
[`search.py`](../../src/mjlab_microduck/wonderduck/breakdance/search.py). The single
command above has not been run from start to finish without the earlier policy, so
expect a similar windmill, not the same one.
