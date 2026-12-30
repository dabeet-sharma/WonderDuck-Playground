# Pogo stick

The WonderDuck stands on a small pogo stick and bounces in place, about three hops a second, without anyone holding it.
It also stands still on the stick before the bounce, and stops and stands still again after it.

**Status:** trained, and works in simulation. The [printable stick](../../hardware/pogo-stick/README.md) has not been built,
and nothing has run on a real robot.

[Video: a whole ride at real speed](media/pogo-stick.mp4). It stands, bounces for five seconds, stops and stands.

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

## Start and finish

The duck's feet are strapped to pegs 10 cm above the floor, and it has no arms. It cannot climb on or step off, so a
person puts it on the stick and lifts it off. What it does by itself is wait and stop:

1. **Start.** A person stands the duck on the stick and lets go. A second policy, `still.onnx`, holds it upright with the
   foot of the stick flat on the floor, for as long as needed.
2. **Bounce.** On a start command the bounce policy takes over from that pose.
3. **Stop.** On a stop command the bounce goes on until the duck feels upright within 3°, which takes about half a
   second. Stopping out of a lean is what tips it over, so this wait matters. The wait gets less strict by 2° for every
   second it lasts. Then `still.onnx` takes over, wherever in a hop the duck is, and brings it to rest.
4. **Finish.** It stands still until it is lifted off.

The standing policy was trained after the bounce, from moments recorded out of 20 seconds of bouncing, so it has seen
every part of a hop. The bounce policy was not changed.

## Results

### A whole ride

100 random robots and sticks per test, seeds 810000 to 810099. Each one is let go, stands for 2 to 3 seconds, bounces for
20 seconds, is told to stop at a random moment and then has to stand for 10 seconds. A ride counts only if the duck never
fell, never wandered off by 60 cm, kept bouncing while it should and was at rest within 4 seconds of the stop command.

| | Normal | Shoved every 3 s | Weak battery (6.6 V) | Slippery floor (friction 0.35) | Late motion sensor (20 ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole ride done | **87 of 100** | **74 of 100** | **90 of 100** | **46 of 100** | **62 of 100** |
| Lost while standing at the start | 0 | 0 | 0 | 0 | 0 |
| Lost while bouncing | 5 | 20 | 3 | 41 | 28 |
| Lost while stopping or standing after | 8 | 6 | 7 | 13 | 10 |
| Stop command to the last hop | 0.5 s | 0.5 s | 0.6 s | 0.5 s | 0.4 s |
| The slowest of those | 1.9 s | 2.2 s | 2.5 s | 1.1 s | 0.8 s |

The late sensor score looks lucky: on 140 other robots (seeds 910000 to 910039 and 911000 to 911099) only 62 rides, 44%,
were done, so expect about half. The other tests came out about the same on 40 new robots each: 37, 30, 38 and 16 done.

On a normal floor about one stop in twelve still tips the duck over, nearly always within two seconds of the stop. So
keep a hand ready when you tell it to stop. A shorter bounce does not make the stop safer: after 6 seconds of bouncing,
90 of 100 rides were done and all 10 losses came at the stop (seeds 820000 to 820099). The shoves go on while the duck
stands still, and it copes with most of them there: most of the shoved losses come during the bounce, and half of those from a shove just as it
starts. All rides are in [`eval/ride.json`](eval/ride.json) and [`eval/short-ride.json`](eval/short-ride.json).

### The bounce alone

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

- **Set-up.** Both policies take the usual 61 values and give 14 joint targets, with all commands at zero. The robot's
  software needs a skill entry that runs `still.onnx`, switches to `policy.onnx` on a start command, and on a stop command
  switches back at the first moment the duck is upright within 3°, as in [`evaluate.py`](../../src/mjlab_microduck/wonderduck/pogo/evaluate.py).
  That entry has not been written or tested.
- **Getting on.** Strap the feet to the pegs, hold the duck upright by the handlebar with the foot flat on the floor, start
  the standing policy and let go.
- **Getting off.** Send the stop command with a hand ready under the body. Once it stands still, hold it, switch the skill
  off and undo the straps. It cannot step off by itself.
- **Falls.** It falls from about 20 cm. Start on a soft mat, with a loose tether from above that a person holds.
  Use a swivel, since the duck turns as it bounces.
- **What is guessed:** the friction of the printed slider, the give of the straps and the rubber foot.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.pogo.evaluate --out result.json          # the bounce alone
uv run python -m mjlab_microduck.wonderduck.pogo.evaluate --ride --out ride.json    # stand, bounce, stop, stand
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.pogo.video pogo.mp4 --ride --seconds 5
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

The standing policy is trained afterwards, with the bounce policy in the repository:

```bash
P="uv run python -m mjlab_microduck.wonderduck.pogo.still"
$P runs/still --minutes 30 --std 0.15
$P runs/still-finish --start runs/still/model_XXXXX.pt --minutes 45 --std 0.08 --rate 1e-4 --stride 0.5 --fall-cost 15
```

The released one took about 60 minutes in three rounds, while its task was still changing, so these commands sum it up
and have not been run from start to finish either.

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
- **Stopping is practised from recorded moments.** Letting the bounce policy hop first and then handing over was five
  times slower to learn from than starting each attempt at a recorded moment of the bounce.
- **A flat foot.** The first standing policy often came to rest on the rim of the stick's foot, looked fine for a few
  seconds and then tipped over. Paying for a flat foot and asking for ten seconds of standing, not five, ended that.
- **What did not help.** Training the bounce on more slippery floors and later sensors made it worse on both. Waiting for a
  moment with little tipping speed, or bouncing again when the stop goes wrong, did not make stops safer. Giving the
  standing policy more freedom changed its pose so much that the bounce could no longer start from it. What tips a stop
  is mostly sideways speed, which the duck cannot feel.
