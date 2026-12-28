# Pogo stick

The WonderDuck stands on a small pogo stick and bounces in place, about three hops a second, without anyone holding it.

**Status:** trained, and works in simulation. The [printable stick](../../hardware/pogo-stick/README.md) has not been built,
and nothing has run on a real robot.

[Video: ten seconds at real speed](media/pogo-stick.mp4)

## How it works

- **The stick.** Two pegs on a tube, with a steel spring and a sliding rod inside, and a rubber foot 7 cm wide. It weighs
  about 150 g.
- **Only the feet are tied to it**, with a strap over each. It looks as if a clip to the body would help, but the duck needs
  to swing the stick under itself in the air. Where the foot lands is what keeps it up, just as a running animal puts its
  foot under its body.
- **The legs keep the bounce going.** They bend and stretch in time with the spring and put back what every landing loses.
  The spring does the rest: the motors give about 6 W on average.
- **It feels its way.** The policy gets the same 61 values as walking does: turning speed, which way is down, the joints and
  its last action. It is not told where it is or how high it hops, so it slowly drifts.

## Results

100 random robots and sticks per test, seeds 800000 to 800099, 20 seconds each. A run counts only if the duck did not fall,
did not end up more than 60 cm away and never stood still for a second.

| | Normal | Shoved every 3 s | Weak battery (6.6 V) | Slippery floor (friction 0.35) | Late motion sensor (20 ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bounced for 20 s | **96 of 100** | **95 of 100** | **92 of 100** | **62 of 100** | **66 of 100** |
| Fell | 2 | 5 | 8 | 37 | 33 |
| Wandered off | 2 | 0 | 0 | 1 | 1 |
| Hops per second | 3.3 | 3.3 | 3.3 | 3.4 | 3.4 |
| Height of a hop | 39 mm | 39 mm | 38 mm | 38 mm | 39 mm |
| Moved in 20 s | 7 cm | 10 cm | 7 cm | 12 cm | 10 cm |
| Largest lean | 11° | 14° | 14° | 19° | 15° |
| Motor power, average | 5.8 W | 5.8 W | 4.3 W | 5.9 W | 6.0 W |

The rows below the first three are the middle result of the 100. The shoves are sideways, 0.15 m/s each.

Each robot has its own battery voltage, motor delay (15 to 30 ms), floor grip, weight, spring (15 % softer to 15 % stiffer),
sliding friction and sensor errors, and is let go up to 3° crooked. The test runs in the repository's replay simulator, not
in the one used for training. All trials are in [`eval/pogo-stick.json`](eval/pogo-stick.json).

The weak spots are a slippery floor and a motion sensor that reports late: about one in three tips over. Both matter on a
real robot, so use a floor with good grip and check the sensor's delay first. With a weak battery, most of the misses tip in
the first two seconds, before the bounce has settled.

It also turns to its left while it bounces, about once every five seconds. Nothing asks for that; the policy just ended up
that way.

## On the real robot

Not tried. The stick has to be printed and built first.

- **Set-up.** The policy takes the usual 61 values and gives 14 joint targets, with all commands at zero. It needs its own
  skill entry in the robot's software, and must be started at the moment a person lets go of the stick. Neither has been
  tested.
- **Stopping.** It does not know how to stop or get off. Catch it under the body and switch the skill off.
- **Falls.** It falls from about 20 cm. Start on a soft mat, with a loose tether from above that a person holds.
  Use a swivel, since the duck turns as it bounces.
- **What is guessed:** the friction of the printed slider, the give of the straps and the rubber foot.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.pogo.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.pogo.video pogo.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train) made for running, which needs `gcc` and
has only been run on Linux.

```bash
P="uv run python -m mjlab_microduck.wonderduck.pogo.train"
# Copy the found bounce, then learn with a helping hand that fades
$P runs/first --minutes 40 --follow 0.5 --help-at-start 1 --std 0.2 --entropy 0.001
# The same without the bounce to copy, on all the different robots, with small shoves
$P runs/second --start runs/first/model_XXXXX.pt --minutes 60 --help-at-start 0.05 --std 0.1 --entropy 0 \
  --push 0.1 --tidiness 0.5 --rate 1e-4
# Finish in small steps
$P runs/finish --start runs/second/model_XXXXX.pt --minutes 25 --std 0.05 --entropy 0 --push 0.1 --tidiness 0.5 \
  --rate 5e-5 --stride 0.3 --fall-cost 15
```

The released policy took about two and a half hours of training in eleven rounds, while the stick and the task were still
changing. The commands above sum that up, but have not been run from start to finish, so expect a similar bounce, not the
same one.

What it took to get there:

- **A first bounce to copy.** A clock moves the legs up and down, and a search ([`search.py`](../../src/mjlab_microduck/wonderduck/pogo/search.py))
  finds the beat, the size and the balancing that keep it up for about a second.
- **Standing still must not pay.** Early runs learned that not hopping is the safest way not to fall. Now standing on the
  floor for 0.6 seconds ends the attempt, and most of the pay depends on how well it hops.
- **A helping hand that lets go.** In training, a gentle force first holds the duck upright. It fades as the duck gets
  better, and is gone at the end. Without it, the hopping was forgotten before the balance was learned.
- **A wider foot.** With a 4 cm foot, robots with slow motors always tipped. The foot is now 7 cm wide.
- **Longer practice.** A slow sideways drift builds up for 10 to 20 seconds before it tips the duck. Attempts of 12 seconds
  never showed that, so they last 30 seconds now.
- **Small steps at the end.** Training got stuck at about 87 % until the steps were made smaller and a fall cost more. That
  cut the falls to less than half within 20 minutes.
