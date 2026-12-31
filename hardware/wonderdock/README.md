# WonderDock: a self-charging dock for WonderDuck

WonderDuck finds the dock by its tag, turns round, lines up and sits down. Sitting moves it backward and down, which
drops a small charging tail between two sprung contacts. Its own 8.4 V charger then charges it through its normal
charging port. Nothing on the robot is cut, drilled or rewired, and no policy has to be trained: the duck uses the
walking and sitting policies it comes with.

| Docked | Leaving |
|---|---|
| ![](renders/docked.jpg) | ![](renders/away.jpg) |

[Video of one simulated docking](media/dock.mp4), at twice the real speed.

**Status: works in simulation, not yet built.** The duck docked in 200 of 200 random starts, with simulated camera,
odometry and servo errors. The program for the real robot has run against a stand-in for the robot's software only.
Nothing has been printed, wired or tried on a real WonderDuck. It charges a lithium battery, so have someone who knows
electronics check the wiring before use.

## How it works

- **The tail** is a printed block on the battery cover, held by foam tape. A short lead runs from it to the charging
  port, which opens toward the duck's own left. A copper strip on each side of the tail carries plus and minus.
- **The dock's springs** press on the strips from both sides, so their forces cancel and don't push the duck out. There
  are no magnets, so the duck only has to overcome a little friction to leave.
- **The mouth** is a funnel, open to the front and to the top. Its upper edges slope outward, because the tail comes in
  from above as the duck sits down. To leave, the duck stands up and walks off.
- **[The routine](docs/docking.md)** in [`routine/`](routine) does the finding, lining up and checking.
- **An ideal diode in the tail** is there because the duck's charging port is wired straight to its battery. Without it,
  the bare strips would be live whenever the duck walks around.
- **A cutoff in the dock** switches the contacts on only for short probes until it finds a duck, and off again when the
  battery is full, after 120 minutes, or on a fault.
- **An AprilTag** (36h11, id 0, 80 mm black square, centre 179 mm above the floor) shows the duck where the dock is.

## Parts to buy

| Part | Count | Note |
|---|---|---|
| WonderDuck's own 8.4 V 2 A charger | 1 | comes with the robot; use no other |
| DC plug, right angle, with leads, 3 A | 1 | 5.5 x 2.1 mm **expected, measure first** |
| Panel DC socket, 5 A, with nut | 1 | must fit the charger's plug |
| SM74611KTTR ideal diode | 1 | goes in the tail |
| Resettable fuse, 2.5 A hold, 16 V or more | 2 | one at the duck's plug, one in the dock |
| ESP32-C3 board | 1 | the cutoff |
| INA219 current sensor module | 1 | 0.1 ohm shunt, 3.2 A range |
| 5 V relay module, 5 A or more, active high | 1 | must switch from a 3.3 V signal |
| Buck converter, 8.4 V in, 5 V out | 1 | |
| Phosphor bronze strip, 0.25 x 8 mm | 120 mm | two springs of about 52 mm |
| Copper or nickel strip, 0.2 mm, 34 x 27 mm | 2 | the tail's contacts |
| M3 x 8 and M2 x 8 self-tapping screws, M3 ring terminals | few | |
| 1.1 mm double-sided foam tape, rubber feet, 20 AWG silicone wire | | |

## Printing

About 250 g of PETG. PLA softens near warm contacts, so avoid it. [`print/`](print) holds the STL files laid out for
the bed, and the same parts laid out together as 3MF.

- 0.2 mm layers, 3 walls, 25 % infill.
- The body prints on its base, the tail with its hollow side down, the mount and lid on their flat sides. These should
  need no supports. The sign prints lying on its back.
- Print `wonderdock_tag.pdf` at 100 %. The black square must measure 80 mm.
- The socket hole is 8 mm. Measure your socket's thread before printing the body.

## Assembly

1. Do the [first-day checks](docs/first-day.md) before wiring or printing anything that depends on the plug.
2. Wire the tail, and test it before it meets the duck: [wiring](docs/wiring.md).
3. Slide the tail onto its mount from above and fit the M2 screw.
4. Bend the springs as drawn. Each lies down the sloped edge, and its rounded lower end stands 4.5 mm out of the cheek.
   Bend the front edge back a little, so the tail can't catch it. Screw the top to its pad with a ring terminal, and lead
   the wire down the outside and through the lid's slot.
5. Wire the bay, load the firmware, and test the dock with no duck.
6. Close the lid, drop the sign into its sleeve and stick the tag inside the square, the right way up.
7. Tape the mount to the battery cover, centred left to right. Sit the duck by the dock and set the height so the strips
   face the springs.
8. Stand the dock on a hard, bare floor with its back against a wall, away from anything that burns. Stay with it for
   the first charges.

Take the tail and its plug off for headstands and other stunts. In random extreme leg poses, about one in seven brings
the left leg within 14 mm of the port, where the plug is.

## What has been checked

| Check | Result | Limits |
|---|---|---|
| Docking from random starts 0.4 to 1 m away | 200 of 200 in two sets of 100 (95 % range 98 to 100 %), 193 at the first try, half within 35 s | simulation, with guessed sensor errors |
| Rest in the dock for 20 s, then leave | all 200 stayed connected and walked out; 2 had contact breaks of 0.02 s | same |
| Sitting down on purpose off target | connects from about 24 mm too deep to 16 mm too shallow and 16 mm to either side; 8 degrees of turn only toward one side | same, without the camera, on a grid of 189 positions |
| The robot's own program | docks, leaves and calibrates against a stand-in for the robot's software | never run on a robot |
| Gaps, seated duck in the dock | 17 mm at the closest, also with the head back and turned; 9 mm if it sits 5 mm deeper, 1 mm at 16 mm deeper. In the docking runs the duck's back usually came to rest against the mouth's front edges, about 12 mm deeper than drawn | Hiwonder's 3D model, not a real robot |
| Plug beside the left leg | at least 27 mm free while sitting down | same |
| Contact force | about 0.5 N on each side | computed spring, not measured |
| Cutoff logic | all tests pass on a PC | never run on an ESP32 |
| Tag | the printable file decodes as id 0 at the right size | not tried with the duck's camera |

The mount has a sliver about 0.5 mm thick at the edge of its feet, which may not print. It should only matter for looks.

To repeat them, from `sim/`: `python fit.py ../../../src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene_visual.xml parts`,
and `python plug.py` with the same scene file. The docking test is in [`docs/docking.md`](docs/docking.md). For the cutoff, see the first line of
[`electronics/test_cutoff.cpp`](electronics/test_cutoff.cpp).

## Files

- [`source/`](source): the CAD source, one text file per part, with `main.asm.txt` placing them. In millimetres.
- [`print/`](print): STL, 3MF and the tag
- [`electronics/`](electronics): cutoff firmware and its tests
- [`routine/`](routine): the docking routine, its simulation, and the program for the robot
- [`sim/`](sim): the checks above and their results
- [`docs/wiring.md`](docs/wiring.md), [`docs/first-day.md`](docs/first-day.md), [`docs/docking.md`](docs/docking.md)

The docking approach follows the MicroDock in [Microduck Playground](https://github.com/Vottivott/microduck-playground).
