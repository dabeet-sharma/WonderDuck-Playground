# WonderDock: a self-charging dock for WonderDuck

WonderDuck backs up to the dock, sits, and scoots a small charging tail between two pairs of sprung contacts. Its own
8.4 V charger then charges it through its normal charging port. Nothing on the robot is cut, drilled or rewired.

| Docked | Leaving |
|---|---|
| ![](renders/docked.jpg) | ![](renders/away.jpg) |

**Status: a design, not yet built.** Checked against Hiwonder's 3D model and in simple simulations. Nothing has been
printed, wired or tried on a real WonderDuck, and the docking routine and its policy are [planned](docs/docking.md),
not written. It charges a lithium battery, so have someone who knows electronics check the wiring before use.

## How it works

- **The tail** is a printed block on the battery cover, held by foam tape. A short lead runs from it to the charging
  port, which opens toward the duck's own left. A copper strip on each side of the tail carries plus and minus.
- **The dock's springs** press on the strips from both sides, so their forces cancel and don't push the duck out. There
  are no magnets, so the duck only has to overcome a little friction to leave.
- **The mouth** is a funnel that guides the tail in. It is open on top, so the duck should also be able to stand
  straight up out of it. That is not simulated yet.
- **An ideal diode in the tail** is there because the duck's charging port is wired straight to its battery. Without it,
  the bare strips would be live whenever the duck walks around.
- **A cutoff in the dock** switches the contacts on only for short probes until it finds a duck, and off again when the
  battery is full, after 120 minutes, or on a fault.
- **An AprilTag** (36h11, id 0, 48 mm black square, centre 179 mm above the floor) shows the duck where the dock is.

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
| Phosphor bronze strip, 0.2 x 8 mm | 150 mm | the springs |
| Copper or nickel strip, 0.2 mm, 24 x 28 mm | 2 | the tail's contacts |
| M3 x 8 and M2 x 8 self-tapping screws, M3 ring terminals | few | |
| 1.1 mm double-sided foam tape, rubber feet, 20 AWG silicone wire | | |

## Printing

About 190 g of PETG. PLA softens near warm contacts, so avoid it. [`print/`](print) holds the STL files laid out for
the bed, and the same parts on two plates as 3MF.

- 0.2 mm layers, 3 walls, 25 % infill.
- The body prints on its base, the tail with its hollow side down, the mount on its flat side. These need no supports.
  Look at the lid and sign in your slicer first; they have not been checked for supports.
- Print `wonderdock_tag.pdf` at 100 %. The black square must measure 48 mm.
- The socket hole is 8 mm. Measure your socket's thread before printing the body.

## Assembly

1. Do the [first-day checks](docs/first-day.md) before wiring or printing anything that depends on the plug.
2. Wire the tail, and test it before it meets the duck: [wiring](docs/wiring.md).
3. Slide the tail onto its mount from above and fit the M2 screw.
4. Bend the springs so the free bow stands 6 mm out of the cheek, feed each through its slit, and screw it to the back
   with a ring terminal.
5. Wire the bay, load the firmware, and test the dock with no duck.
6. Close the lid, drop the sign into its sleeve and stick the tag inside the square.
7. Tape the mount to the battery cover, centred left to right. Sit the duck by the dock and set the height so the strips
   face the springs.
8. Stand the dock on a hard, bare floor with its back against a wall, away from anything that burns. Stay with it for
   the first charges.

Take the tail and its plug off for headstands and other stunts. In random extreme leg poses, about one in seven brings
the left leg within 14 mm of the port, where the plug is.

## What has been checked

| Check | Result | Limits |
|---|---|---|
| Gaps, seated duck in the dock | 10 mm at the closest, also with the head back and turned | Hiwonder's 3D model, not a real robot |
| Plug beside the left leg | at least 27 mm free while sitting down | same |
| Sideways miss, heading straight | connects from -25 to +25 mm | rigid planar duck, constant push of 1.5 or 2.5 N, no legs |
| Heading error, centred | connects from -10 to +10 degrees | same |
| Both errors together | fails sooner if they add up the wrong way, for example -20 mm with +5 degrees | same |
| Contact force | 0.46 N or more on each side | computed spring, not measured |
| Cutoff logic | all tests pass on a PC | never run on an ESP32 |
| Tag | the printable file decodes as id 0 at the right size | not tried with the duck's camera |

The mount has a sliver about 0.5 mm thick at the edge of its feet, which may not print. It should only matter for looks.

To repeat them, from `sim/`: `python fit.py ../../../src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene_visual.xml parts`,
`python push.py` and `python plug.py` with the same scene file. For the cutoff, see the first line of
[`electronics/test_cutoff.cpp`](electronics/test_cutoff.cpp).

## Files

- [`source/`](source): the CAD source, one text file per part, with `main.asm.txt` placing them. In millimetres.
- [`print/`](print): STL, 3MF and the tag
- [`electronics/`](electronics): cutoff firmware and its tests
- [`sim/`](sim): the checks above and their results
- [`docs/wiring.md`](docs/wiring.md), [`docs/first-day.md`](docs/first-day.md), [`docs/docking.md`](docs/docking.md)

The docking approach follows the MicroDock in [Microduck Playground](https://github.com/Vottivott/microduck-playground).
