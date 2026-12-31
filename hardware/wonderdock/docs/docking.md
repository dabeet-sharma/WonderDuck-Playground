# Docking on its own

The code is in [`../routine/`](../routine). It uses only the policies the duck comes with: walking, and sitting down and
standing up. Nothing has to be trained.

## The sequence

1. **Find the tag** by turning on the spot in steps.
2. **Walk** to the dock's axis and in along it, to 22 cm out, watching the tag.
3. **Turn round** by about 120 degrees and look back over the shoulder at the tag. That fixes the position after the turn.
4. **Line up** by walking backward, then with short bursts of steps. What each burst does was measured in simulation
   (`steps.json`), and the routine corrects those numbers while it runs.
5. **Sit down.** This moves the trunk about 69 mm back and 50 mm down, and turns it about 9 degrees left. The routine
   aims for that, 12 mm deeper than needed. The throat has room for a sit about 24 mm too deep or 16 mm too shallow.
6. **Check** that the battery voltage has risen. If not: stand up, step out and try again, five times at most. A miss
   usually comes from a camera that reads a little off, and that repeats. So each retry aims somewhere else: 16 mm
   deeper, 14 mm less deep, then 14 mm to each side (`retry_aims`).
7. **Rest** until the battery is full, then stand up and walk off.

## In simulation

It needs Hiwonder's `sitstand.onnx`, which is not in this repository. It is published in
[vplanes/wonderduck-policies](https://huggingface.co/vplanes/wonderduck-policies) under `stock/hiwonder/`
(Apache-2.0, SHA-256 `e65bd2582d1db58b305f4c9474896537818bda5c4b561e5757254e1b2a32dcfc`).

```
uv run --with opencv-python-headless python hardware/wonderdock/routine/evaluate.py sitstand.onnx --first-seed 2000
```

Result: 100 of 100, in [`../sim/docking_results.json`](../sim/docking_results.json), and 100 of 100 again from other
starts (`--first-seed 3000`, [`../sim/docking_results_new_starts.json`](../sim/docking_results_new_starts.json)).
193 of the 200 connected at the first try.

An earlier shape reached 98 of 100 with 87 at the first try. Its misses came from the camera reading the depth 15 to
30 mm off, the same on every retry. Since then the throat is 10 mm deeper, the springs sit 8 mm further forward and are
0.25 mm thick instead of 0.2 mm, the tag is 80 mm instead of 48 mm, and each retry aims somewhere else.
The starts are 0.4 to 1 m away, up to 45 degrees off the dock's axis, facing anywhere.

The routine sees only what the robot would give it: a drawn camera picture with the real lens, tilt, joint angles,
odometry and voltage, all with errors. **The sizes of those errors are guesses** (`Errors` in `sim_robot.py`). So are the
rise in voltage and the floor's grip. Nothing stands in the way, and the light is even.

`video.py` films a run. `measure_steps.py` measures the bursts again after a change of the walking policy.

## On the robot

**Not tried yet.** Written against version 63 of the robot's local interface. Finish the
[first-day checks](first-day.md) first, including whether the duck may charge while it is switched on.

The robot needs Python 3 with numpy and OpenCV 4.7 or newer. Copy both folders, because the dock's program shares its
connection to the robot with the soccer program:

```
scp -r hardware/wonderdock/routine src/mjlab_microduck/wonderduck/soccer <user>@<robot>:
ssh <user>@<robot>
export PYTHONPATH=~
cd routine
```

Keep the floor clear for 1.5 m, keep a hand near the duck, and leave the gamepad and the robot's control page idle.
Ctrl-C ends the program, and so does Stop in the robot's web page.

1. **See the tag, moving nothing:** `python3 wonderdock.py tag`. Put the duck at a measured spot and compare. The robot
   reports its camera's lens numbers itself. If the distance is off by more than 5 %, calibrate the camera first.
2. **Measure the sit:** with the charger unplugged, stand the duck 35 to 50 cm in front of the dock, facing it, and run
   `python3 wonderdock.py calibrate`. It sits and stands five times and saves the aim in `wonderdock.json`, together with
   the voltage rise that sitting alone causes. **Do not skip this.** The real sit will differ from the simulated one.
3. **First docking:** `python3 wonderdock.py dock`, and stay with it. Then `python3 wonderdock.py leave`.
4. **Whole round:** `python3 wonderdock.py charge` docks, waits until the battery is full, and walks out.

Every run adds to `wonderdock.log`.

If it lines up well but does not connect, change `sit_x` (smaller is deeper), `sit_y` and `sit_heading` in
`wonderdock.json`. If it connects but reports no charging, look at `charge_rise`.

To try the program without a robot: `uv run --with opencv-python-headless python tests/wonderdock_stand_in.py sitstand.onnx dock leave`

Not made yet: deciding by itself when to charge, and finding a dock that is out of sight or more than about 1 m away.

The idea of a tagged dock with a charging tail follows MicroDock in
[Microduck Playground](https://github.com/Vottivott/microduck-playground). This routine and its code were written for
WonderDuck.
