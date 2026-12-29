# Go-kart racing

The duck sits in [WonderKart](../../hardware/wonderkart/README.md), a printable go-kart, and drives it with its feet. The
left pedal drives the left rear wheel and the right pedal the right one. It follows a taped track by its own camera and
overtakes slower ducks.

**Status:** works in simulation; the kart has not been built, and nothing has run on a real robot. Nothing is
trained: a seated duck has no balance to keep, so the feet follow a written rule, and the driving is a program too.

[![Two ducks in go-karts, side by side](../../hardware/wonderkart/renders/kart.jpg)](media/race.mp4)

[Video of one race](media/race.mp4) (seed 201, real speed). The red kart overtakes the teal one. The bars show how far
each foot presses.

## Results

| Test | Result | Rate (95% interval) | Seeds |
| --- | ---: | --- | --- |
| Three laps of the circuit, alone | 30/30 finished | 100% (89–100%) | 100–129 |
| Three laps of an oval, alone | 10/10 finished | 100% (72–100%) | 300–309 |
| **Overtake a slower duck within two laps** | **27/30** | 90% (74–97%) | 200–229 |
| No contact in those races | 21/30 | 70% (52–83%) | 200–229 |

The seeds were not used while choosing the driver's settings. An earlier shape of the kart, before its parts were made
stronger, gave nearly the same on them: 27 of 30, with contact in 7. Every run is listed in [`eval/`](eval/).

- **Laps alone:** the circuit is 9.4 m long and fits in 3.4 x 2.0 m, with bends both ways. The best lap took 16.0 s, and half were under 19.8 s. The kart
  stayed within 10 cm of the middle of the line. On the oval, one run (seed 302) moved to
  the blue lane for 5 s with no other kart there, and then came back.
- **Races:** the duck starts about 0.8 m behind another duck that drives at 65% of its speed, and has two laps to get past. In
  9 of the 30 races the karts touched. In eight that lasted at most 1.3 s; in one (seed 226) they rubbed for 14.5 s and the
  duck did not get past. The other duck keeps to its lane and does not defend.
  Two equally fast ducks have not been tried.

Each run has a different kart and different errors: motors up to 12% apart, battery, grip, servo voltage and delay, a
camera that points up to a few degrees wrong, picture noise, 80 ms of camera delay and a drifting gyro. **The sizes of
these errors are guesses.** The light is even, and the floor is flat and plain. In these runs the duck sees the other
one as simple shapes. One race with the detailed look (seed 201) also ended in a clean pass.

Repeat them (about half an hour on four CPU cores without a GPU, when split over the seeds):

```bash
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 3 --first-seed 100 --seeds 30
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 3 --first-seed 300 --seeds 10 --track oval
uv run python -m mjlab_microduck.wonderduck.kart.race --laps 2 --first-seed 200 --seeds 30 --rival
uv run python -m mjlab_microduck.wonderduck.kart.video race.mp4 --seed 201 --rival
```

Without a display, set `MUJOCO_GL=egl`, or `MUJOCO_GL=osmesa` on a machine without a GPU.

## How it drives

- **The feet.** The legs hold one pose, and only the ankles move. The motion is packed as a small policy file that goes
  in the slot of the robot's own sitting policy, so the robot's software keeps control of the servos (`pose.py`).
- **The line.** The camera finds green tape on the floor, and the duck remembers the piece of it that it has just seen. It
  aims for a point ahead and turns the wanted speed and turn into two pedal positions. It slows down for bends (`driver.py`).
- **No speedometer.** The duck knows only how far it presses, how fast it turns (its gyro) and what it sees.
- **Overtaking.** Blue tape 30 cm to the outside marks a second lane. When a slower kart is close ahead, found by the magenta
  plate on its back, the duck changes to the blue line. Beside the other kart it keeps looking over its shoulder. It
  goes back only after it has seen the green lane next to it free three times in a row.
- **Losing the line** for more than 1.2 s takes both feet off the pedals, which brakes the kart.

## On the robot

**Not tried yet.** The [first drive](../../hardware/wonderkart/docs/first-drive.md) has the steps. The program (`robot.py`)
has only run against a stand-in for the robot's software, which plays the sockets, the camera's lens and the kart
(`tests/kart_stand_in.py`).

What will probably need work on the real one: the colours in real light, how far the feet push the pedals, and the
table of speed against pedal in `DriverCfg`.
