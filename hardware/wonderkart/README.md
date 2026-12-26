# WonderKart: a go-kart that WonderDuck drives with its feet

WonderDuck sits in the seat with one foot in front of each pedal. The left pedal drives the left rear wheel and the
right pedal drives the right one, so the duck steers with its feet: press both to go straight, press one harder to turn.
The kart has its own battery and motors and no connection to the duck. Nothing on the robot is changed.

![](renders/kart.jpg)

[Video of a simulated race](../../experiments/kart-racing/media/race.mp4).

**Status: works in simulation, not yet built.** Nothing has been printed, wired or tried with a real WonderDuck, and the
parts have not been strength-tested. Have someone who knows electronics and mechanics check it before use. How well the
duck drives and races is measured in [`experiments/kart-racing`](../../experiments/kart-racing/README.md).

## How it works

- **Each pedal** turns about 9 degrees on a hinge and has a spring behind it. A small magnet in the pedal moves toward a
  Hall sensor, so nothing rubs or wears. How far the pedal is pressed sets how fast its wheel turns.
- **The pedals are the only controls.** With both feet off, the motors are shorted and brake the kart.
- **The front wheels swivel** like those of a shopping trolley, so the rear wheels alone decide where the kart goes. The
  steering wheel is for show.
- **A strap** round the duck's body holds it in the seat while it presses.
- **The bright plate** on the back lets a duck behind see the kart by its colour.
- **The kart's own program** learns the pedals at the push of a button. It stops both wheels if a sensor wire is loose,
  if the battery is empty, or if a pedal is stuck.

| | |
|---|---|
| Size | 268 mm long, 178 mm wide, 128 mm to the top of the backrest |
| Top speed | 0.74 m/s in simulation |
| Tightest turn | round one rear wheel |
| Weight | about 640 g with battery, estimated from the slicer settings |

## Parts to buy

| Part | Count | Note |
|---|---|---|
| N20 gear motor, 6 V, 100:1, high power, 3 mm D shaft | 2 | Pololu 1101 or the same |
| ESP32-C3 SuperMini | 1 | the controller |
| DRV8833 motor driver board | 1 | such as Pololu 2130 |
| SS49E linear Hall sensor | 2 | |
| Magnet, 6 x 3 mm disc, neodymium | 2 | glued into the pedals |
| Compression spring, 5 to 6 mm wide, 20 to 22 mm long, 0.3 to 0.5 N/mm | 2 | behind the pedals |
| 623ZZ bearing, 3 x 10 x 4 mm | 8 | four for the swivels, four in the front wheels |
| 4 x AA holder, 2 x 2, and four NiMH cells | 1 | 4.8 V. Not alkaline, not lithium |
| Rocker switch, 13.5 x 8.5 mm hole, 3 A or more | 1 | between the seat and the plate |
| Fuse, 3 A, with an inline holder | 1 | right at the battery |
| Capacitor, 470 µF, 10 V or more | 1 | at the motor driver |
| Resistor, 100 kohm | 2 | to measure the battery |
| M3 x 12 countersunk screw | 6 | seat 4, console 1, steering wheel 1 |
| M3 x 8 countersunk screw | 2 | plate |
| M3 x 12 cap screw | 4 | front beam |
| M3 x 20 cap screw, with locknut and a washer no wider than 6 mm | 2 | swivels |
| M3 x 25 cap screw | 2 | front axles |
| M3 x 40 cap screw | 2 | pedal hinges |
| Hook-and-loop strap, 16 mm wide, 30 cm | 1 | |
| 22 AWG wire for power, thinner for signals | | |

For a track: green and blue tape about 24 mm wide.

## Printing

About 470 g of PETG and 30 g of TPU, plus supports. [`print/`](print) has an STL of each part, and four plates for a
Bambu P1S as 3MF with the walls and infill set. Plates 1 to 3 are PETG and plate 4 is TPU.

- `_x2` in a name means that you need two of it.
- 0.2 mm layers. The seat needs supports under its back, and the pedals a small one.
- The motors sit close to their bays. Print the chassis first and try a motor and a spring before printing the rest.
- Print the plate in a colour that nothing else on your floor has. The robot's program expects magenta and can learn
  another one.

## Assembly

1. **Motors.** Drop each into its bay from above, gearbox outward. Solder their wires first.
2. **Front wheels.** Press a bearing into each side. Put a wheel in each fork with an M3 x 25 screw through the loose leg
   into the threaded one. The wheel must spin freely.
3. **Swivels.** Press two bearings into each arm of the beam, one from each side. The lower one stands about 1 mm out.
   Push an M3 x 20 screw up from inside the fork, then the small washer, then the beam, then the locknut. Tighten until
   there is no play but the fork still falls round by itself.
4. **Pedals.** Glue in the magnets, both with the same side toward the front of the kart. Put a spring in each pocket and
   hold the pedal over its hinge while the M3 x 40 screw goes in from outside. It must spring back by itself.
5. **Electronics.** Wire and test everything on the table first: [wiring](docs/wiring.md). Then fit the sensors in their
   slots behind the pedals and the boards in the nose.
6. **Battery and seat.** Slide the holder into the seat, screw the seat on from below, then the console, which keeps the
   battery in. Fit the switch in the back.
7. **The rest.** Screw on the front beam, the plate and the steering wheel. Stretch the tires over the rims and push the
   rims on the shafts, flat on flat.
8. Pass the strap through the slots of the backrest.

Then follow the [first drive](docs/first-drive.md), which starts with the wheels off the floor.

## What has been checked

| Check | Result | Limits |
|---|---|---|
| The duck fits, and its feet reach the pedals | yes; it slips less than 3 mm in the seat while it drives | simulation, with Hiwonder's 3D model |
| One pedal alone | turns the kart, on both sides | same |
| Parts clash, also with pedals and swivels moved | none, apart from the tires, which are stretched on, and 0.3 mm under the steering wheel | the 3D design |
| Pedal program | all tests pass on a PC | not compiled for the ESP32, never run on one |
| Strength | **not tested**; a rough sum gives 14 MPa in a fork leg if a wheel catches with 60 N | |

## Files

- [`source/`](source): the CAD source, one text file per part, with `main.asm.txt` placing them. In millimetres.
- [`print/`](print): STL and 3MF
- [`electronics/`](electronics): the kart's program and its tests
- [`docs/wiring.md`](docs/wiring.md), [`docs/first-drive.md`](docs/first-drive.md)
- The duck's own program is in [`src/mjlab_microduck/wonderduck/kart/`](../../src/mjlab_microduck/wonderduck/kart).
