# Go-kart racing

The duck sits in [WonderKart](../../hardware/wonderkart/README.md), a printable go-kart, and drives it with its feet. The
left pedal drives the left rear wheel and the right pedal the right one. It follows a taped track by its own camera and
overtakes slower ducks.

**Status:** works in simulation, from sitting still at the start to parked at the end; the kart has not been built, and
nothing has run on a real robot. Nothing is trained: a seated duck has no balance to keep, so the feet follow a written
rule, and the driving is a program too.

A person sets the duck in the kart and lifts it out again. The skill's own part is a safe start, a stop and holding still.

[![Two ducks in go-karts, side by side](../../hardware/wonderkart/renders/kart.jpg)](media/race.mp4)

[Video of one race](media/race.mp4) (seed 1419, real speed). The red kart waits, sets off, overtakes the teal one, stops
and parks. The bars show how far each foot presses.

## Results

Every run goes from start to finish: the kart is set down, the duck waits until it may go, drives its laps, brakes and
parks, and is then watched for three more seconds.

| Test | Result | Rate (95% interval) | Seeds |
| --- | ---: | --- | --- |
| Three laps of the circuit, alone, then park | 30/30 | 100% (89–100%) | 2700–2729 |
| Three laps of an oval, alone, then park | 10/10 | 100% (72–100%) | 2800–2809 |
| **Overtake a slower duck within two laps** | **30/30** | 100% (89–100%) | 2600–2629 |
| No contact in those races | 30/30 | 100% (89–100%) | 2600–2629 |
| Those races finished and parked | 29/30 | 97% (83–99%) | 2600–2629 |
| Set down carelessly: sets off, does a lap and parks | 29/30 | 97% (83–99%) | 2900–2929 |
| Behind an equally fast duck for two laps: no contact | 10/10 | 100% (72–100%) | 3000–3009 |

None of these seeds was used while writing or adjusting the driver. Every run is listed in [`eval/`](eval/).

- **Start.** In every run the duck kept both feet off the pedals until it had seen the line and felt the kart stand
  still for a second, then set off 1.1 to 1.3 s after being set down. The "set down carelessly" runs put the kart up to
  8 cm beside the line and turned about 14 degrees (one standard deviation) from it. One of those 30 (seed 2925) never
  set off; it stayed where it was, with both feet off the pedals.
- **Finish.** Asked to stop, it slowed down along the line and took both feet off: stopped after 0.15 to 0.45 m and
  1.5 to 1.8 s. Parked, no kart moved more than 0.1 mm in the three seconds after, and no pedal was pressed.
- **Laps alone:** the circuit is 9.4 m long and fits in 3.4 x 2.0 m, with bends both ways. The best lap took 16.0 s, and
  half were under 18.5 s. The kart stayed within 16 cm of the middle of the line.
- **Races:** the duck starts about 0.8 m behind another duck that drives at 65% of its speed and takes bends more
  carefully. It got past in all 30 races without touching. In one (seed 2628) it then drifted 60 cm off the outside
  lane, which ends a run, so that one counts as not finished and not parked. The other duck keeps to its lane and does
  not defend. Passing takes long: 36 s on the outside lane on average, because the duck checks carefully before it moves back.
- **Repeated on other karts** (seeds 910000–910019, 911000–911014 and 912000–912005): the duck got past and parked in 20 of
  20 races, but touched the other kart in one, for 0.02 s. It parked after 6 of 6 runs of three laps. Set down carelessly, 14 of 15
  set off; the other one stayed put.
- **An equally fast duck:** it never touched it. It got past once in ten races, and in eight it spent a long time
  beside or behind it on the outside lane without getting by.

**How this version got here.** The first version scored 27 of 30 passes with contact in 9 races (seeds 200–229). The
changes since: it waits to pass until the other kart is nearer, does not close in while it pulls out, looks ahead, beside
and twice behind before it moves back, and no longer changes lanes when it loses its line (which had sent it to the
blue lane on an empty oval). A scoring in between, on seeds 2200–2229, gave 29 of 30 passes with a short touch in 4; what
those showed was fixed before the final scoring above.

Each run has a different kart and different errors: motors up to 12% apart, battery, grip, servo voltage and delay, a
camera that points up to a few degrees wrong, picture noise, 80 ms of camera delay and a drifting gyro. **The sizes of
these errors are guesses.** The light is even, and the floor is flat, level and plain. In these runs the duck sees the other
one as simple shapes.

Repeat them (about 20 minutes on four CPU cores without a GPU, when split over the seeds):

```bash
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 3 --first-seed 2700 --seeds 30
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 3 --first-seed 2800 --seeds 10 --track oval
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 2 --first-seed 2600 --seeds 30 --rival
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 1 --first-seed 2900 --seeds 30 --placed .08 .25
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 2 --first-seed 3000 --seeds 10 --rival --rival-pace 1 --rival-corner .8
uv run python -m mjlab_microduck.wonderduck.kart.video race.mp4 --seed 1419 --rival
```

Without a display, set `MUJOCO_GL=egl`, or `MUJOCO_GL=osmesa` on a machine without a GPU.

## How it drives

- **The feet.** The legs hold one pose, and only the ankles move. The motion is packed as a small policy file that goes
  in the slot of the robot's own sitting policy, so the robot's software keeps control of the servos (`pose.py`).
- **Starting.** Both feet stay off the pedals until the duck sees the line under the kart, sees no kart within 60 cm
  in front, and its gyro shows that nobody is still moving the kart, all for a second (five on the robot). Until it sees
  a line it turns its head left and right. Then it pulls away gently, about a second and a half to full speed.
- **The line.** The camera finds green tape on the floor, and the duck remembers the piece of it that it has just seen. It
  aims for a point ahead and turns the wanted speed and turn into two pedal positions. It slows down for bends (`driver.py`).
- **No speedometer.** The duck knows only how far it presses, how fast it turns (its gyro) and what it sees.
- **Overtaking.** Blue tape 30 cm to the outside marks a second lane. When a slower kart is close ahead, found by the magenta
  plate on its back, the duck changes to the blue line, and does not close in until it is out of the other's lane. To
  move back it must see the green lane free four times in a row: ahead, beside the kart, and twice behind it, for which
  it turns its head 109 degrees.
- **Stopping.** When its time is up it slows down along the line, takes both feet off the pedals, which brakes the
  kart, and stays parked: the feet stay off whatever happens next, so the duck can be lifted out.
- **Losing the line** for more than 1.2 s takes both feet off the pedals. It looks left and right, drives on if the line
  comes back, and parks after six seconds without it.

## On the robot

**Not tried yet.** The [first drive](../../hardware/wonderkart/docs/first-drive.md) has the steps. The program (`robot.py`)
has only run against a stand-in for the robot's software, which plays the sockets, the camera's lens and the kart
(`tests/kart_stand_in.py`).

What will probably need work on the real one: the colours in real light, how far the feet push the pedals, the
table of speed against pedal in `DriverCfg`, and whether the robot lets the head turn far enough to look behind.

## Limits

- The duck does not get in or out by itself, and does not need to: a person does that.
- The kart has no parking brake. Parked on a slope it creeps, about 1 cm a second at 2 degrees. Use a level floor.
- One race in 30 ended off the track, and one careless start in 30 was refused.
- If the robot can't turn its head as far as the simulated one, the duck will stay on the outside lane after a pass.
