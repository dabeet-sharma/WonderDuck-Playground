# Jump rope

The WonderDuck stands still while a rope starts to turn, hops over it every time it comes
round, and stands still again when the rope stops. A hop lifts its feet about 1.5 cm and
lasts about a tenth of a second.

**Status:** trained, and works in simulation. The machine that turns the rope has not been
designed or built, and nothing has run on a real robot.

[Video: ten skips at real speed, then two of them six times slower](media/jump-rope.mp4)

## Results

100 random robots per test, seeds 800000 to 800099. A run counts only if the duck did all ten
skips, the rope never touched it, and it stood still two seconds after the rope had parked.
The first touch ends the run.

| Test | Ten clean skips, then standing | Touched by the rope | Fell | Skips before the first touch, on average |
| --- | ---: | ---: | ---: | ---: |
| Normal (1.45 to 1.55 turns a second) | **100 of 100** | 0 | 0 | 10.0 |
| Weak battery (6.6 V) | **99 of 100** | 1 | 0 | 9.9 |
| Slippery floor (friction 0.4) | **100 of 100** | 0 | 0 | 10.0 |
| Slow rope (1.35 turns a second) | 99 of 100 | 0 | 1 | 10.0 |
| Fast rope (1.65 turns a second) | **100 of 100** | 0 | 0 | 10.0 |
| Told the rope's angle 20 ms late | 87 of 100 | 13 | 0 | 9.2 |
| Shoved once a second (0.1 m/s) | 58 of 100 | 24 | 19 | 7.6 |

On 100 other robots (seeds 910000 to 910099) the normal test gave 100 of 100 again. Asked for
sixty skips in a row, 12 of 20 robots managed all of them (seeds 920000 to 920019). The weak spot
is being shoved: it has only a moment on the ground to catch itself before the next hop.

In the middle trial of the normal test, the rope passed 12 mm away from the duck, both feet were
off the floor for up to 0.115 s, the duck strayed up to 3.6 cm from where it began, and the
floor pushed a foot with up to 30 N, about four times the robot's weight.

Each robot has its own battery voltage (7.0 to 8.2 V), motor delay (15 to 30 ms), floor grip,
weight, starting tilt, sensor errors and place under the rope. The test runs in the repository's
replay simulator, not in the one used for training, with a solid rope. All trials are in
[`eval/`](eval).

## How it works

- **The rope.** The duck has no arms, so two posts 60 cm apart turn the rope. It is 4 mm thick,
  runs in a circle with a radius of 26 cm, and leaves 2 mm above the floor. It waits behind the duck, speeds up,
  passes, and parks behind the duck again. In simulation it is stiff and keeps its shape.
- **Before and after.** Hiwonder's standing policy holds the duck while the rope is parked. The
  skipping policy takes over the moment the rope starts, and gives back half a second after it
  has parked.
- **What the policy is told.** The usual 61 values, five of which carry something new: the rope's
  angle (two values) and speed, how far the duck has turned, and how far ahead of the rope's axis
  it stands.
- **Timing.** The feet are high enough for only a few hundredths of a second, so the hop has to
  start about a third of a second before the rope arrives.

## On the real robot

Not tried. This one needs more than the robot itself:

- **A rope machine.** Two posts with a motor that reports its angle to the robot. The
  policy expects that angle to be right to about 5 ms; 20 ms late cost 13 of 100 runs. A steady
  delay can be measured and taken out, since the rope turns evenly.
- **A sense of place.** Hopping makes the duck creep forward, and the policy corrects that. In
  simulation it gets its place 12.5 times a second, up to 0.12 s late and a few millimetres off, as the depth sensor in the head might measure it against a board fixed in front. The sensor
  and the board are **not** simulated, and the program that would read them is not written.
- **A small program** that fills these inputs, counts the turn with the gyro, and switches between
  the two policies.
- **A real rope bends.** Air and the floor will change its shape. Start with a light, stiff cord, or
  with no rope at all: the hop in time with the motor looks the same.
- Use a full battery.

## Try it

```bash
uv run python -m mjlab_microduck.wonderduck.jumprope.evaluate --out result.json
MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.jumprope.video jump-rope.mp4
```

## Train

No graphics card is needed. It uses the [fast simulator](../running/README.md#train) made for
running, which needs `gcc` and has only been run on Linux.

```bash
# Optional: look for another hop to start from
uv run python -m mjlab_microduck.wonderduck.jumprope.search hop.json --minutes 5

P="uv run python -m mjlab_microduck.wonderduck.jumprope.train"
# Copy the hop, with the rope 8 mm low and a steadying hand
$P runs/first --minutes 10 --follow 0.5 --sink 0.008 --help-at-start 1 --passes 1 8 --no-trip
# The rope comes up and the hand lets go
$P runs/second --start runs/first/model_XXXXX.pt --minutes 15 --sink 0.007 --help-at-start 0.8 \
  --passes 1 10 --no-trip --std 0.11 --entropy 0
# On its own, with falling and creeping away more expensive
$P runs/third --start runs/second/model_XXXXX.pt --minutes 30 --margin 0.008 --passes 1 14 --no-trip \
  --std 0.1 --entropy 0 --fall-cost 10 --stray 2
# Weak batteries, slippery feet and small shoves
$P runs/last --start runs/third/model_XXXXX.pt --minutes 50 --margin 0.01 --passes 1 14 --no-trip \
  --std 0.08 --entropy 0 --fall-cost 10 --stray 2 --hard 0.12 --push 0.06 --rate 5e-5 --stride 0.5
```

The released policy took about 100 minutes of training in eight rounds, while the task was still
changing. The commands above sum that up, but have not been run from start to finish, so expect a
similar result, not the same one.

What it took to get there:

- **First, can it hop at all?** A free search over the leg and neck joints found an upright hop of
  about 15 to 20 mm. The rope needs about 6 mm.
- **A steadying hand that lets go.** Without it, the duck fell after the first skip and hardly ever
  got to practise the second. With it, it learned to string skips together in a few minutes. The
  hand then fades to nothing.
- **A rope that comes up.** It starts 8 mm below its real height and rises while most passes are
  cleared.
- **Look at the misses.** In practice, robots that were told the rope's angle late missed most, and
  later skips failed more often than earlier ones, because the duck crept forward. So the angle is
  now corrected for its delay, the duck is told its place, and the rope runs in a slightly wider
  circle.
