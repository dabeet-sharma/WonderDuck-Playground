# A bicycle for WonderDuck

A small printed bicycle that the duck pedals, balances and steers by itself. Its feet are strapped to the pedals. It has no
hands, so it steers with its head: the handlebars reach up and hold two pegs on the duck's helmet.

![The duck on its bicycle](renders/riding.jpg)

**Status: rides in simulation, not yet built.** Nothing has been printed or tried on a real WonderDuck. How it rides, and
how well, is in [the experiment](../../experiments/bicycle/README.md). Have someone qualified check the design before you
use it.

## How it works

- **Pedals.** The cranks sit on the rear wheel's own axle. There is no chain and no freewheel, so the pedals always turn
  with the wheel, and the duck brakes by holding its feet back. One turn moves it 31 cm.
- **Steering.** The steering axis passes through the joint that turns the duck's head. The pegs slide in slots in the
  helmet's ears, so the head can turn the handlebars but doesn't carry their weight.
- **Side wheels.** They sit behind the feet and have two heights. At 3 mm above the floor they help with the first rides.
  At 6 mm they stay clear in normal riding and are there to catch a fall before a pedal hits the floor. Keep them on.
- **Steel where it bends.** One M5 bolt runs through both cranks and one through the fork. In the strength estimates the
  printed shafts would have broken without them.

## Parts to buy

| Part | Count | Where |
|---|---|---|
| 6800 bearing, 10 x 19 x 5 mm | 4 | two at the rear axle, two on the fork |
| 624 bearing, 4 x 13 x 5 mm | 2 | front wheel |
| M5 x 70 hex bolt with lock nut, steel, class 8.8 | 1 | up through the fork, holds the handlebars |
| M5 x 35 hex bolt with nut, steel, class 8.8 | 1 | through both cranks and the rear wheel |
| M4 x 60 bolt with nut, steel | 2 | pedals |
| M4 x 30 bolt with lock nut | 1 | front axle |
| M3 x 30 bolt with nut | 2 | side-wheel bar |
| M3 x 20 bolt with nut | 4 | the two frame halves |
| M3 x 16 bolt with two nuts | 2 | side wheels |
| M3 x 10 self-tapping screw | 4 | saddle |
| Hook-and-loop strap, 16 mm wide, about 30 cm | 1 | the duck's body to the saddle |
| Hook-and-loop strap, up to 12 mm wide, about 15 cm | 2 | feet to pedals |
| Elastic cord 2 mm, 3 mm foam, thin grippy rubber tape | few | chin strap, inside the helmet, on the pedals |

## Printing

About 333 g of PETG and 24 g of TPU, plus supports. [`print/`](print) holds:

- four plates as 3MF for a 256 mm bed (three PETG, one TPU for the tires), with each part turned the way it should be
  printed and its own walls, infill and supports
- every part as STL, in millimetres and in the position it was drawn, not laid out for a bed

| Part | Print | Walls, infill |
|---|---|---|
| `frame_right`, `frame_left` | 1 each | 4, 30 % |
| `rear_wheel`, `front_wheel` | 1 each | 4, 30 % |
| `tire` (TPU) | 2 | 3, 20 % |
| `crank` | 2 | 6, 100 %, on its long edge with supports |
| `pedal_left`, `pedal_right` | 1 each | 4, 40 % |
| `fork` | 1 | 6, 100 %, flat back down |
| `handlebar` | 1 | 5, 30 %, flat back down |
| `saddle` | 1 | 4, 40 % |
| `helmet` | 1 | 3, 30 %, with supports |
| `side_wheel_bar` | 1 | 5, 50 % |
| `side_wheel` | 2 | 3, 30 % |

Print the cranks and the fork the way the plates have them. Their strength depends on which way the layers run. The shafts
are drawn 9.9 mm wide for 10 mm bearings, so print one crank first and sand it until it slides in.

## Assembly

1. Stretch the tires onto the wheels. Press the 624 bearings into the front wheel.
2. Put a 6800 bearing in each frame half from the wheel's side. Put the other two on the fork's shaft: one against its
   shoulder and one 27 mm higher.
3. Slide an M4 nut into each crank. Close the frame halves around the fork's bearings and the rear wheel, and fit the four
   M3 x 20 bolts.
4. Push a crank into the wheel from each side, with the pedals opposite each other. Fit the M5 x 35 bolt and tighten it
   until the cranks have no play. The wheel must still spin freely.
5. Put the handlebars on the fork, fit the M5 x 70 bolt from below and tighten the nut. The fork must swing freely.
6. Fit the front wheel, the pedals (they must turn freely), the saddle and the side wheels at the low setting.
7. Line the helmet with foam. Put it on the duck with its ears level with the head joint and fasten the cord under the
   chin.
8. Sit the duck on the saddle, robot off. Guide the pegs into the ears, strap the body, then strap each foot with its toes
   forward and its middle over the pedal's bolt. To get it on and off later, see
   [the experiment](../../experiments/bicycle/README.md#getting-on-and-off).
9. Turn the rear wheel slowly by hand for a full turn, and steer fully both ways. If anything touches or pulls, stop there.

## What was checked, and how

Everything here comes from calculation or simulation.

- **Clearance.** In ten pedal and steering positions the closest moving parts are the pedals, 1.0 mm from the ankles'
  shells. The saddle touches the body by design.
- **Strength**, for a typical PETG print, one part at a time. A safety factor of 1 means it is about to break. A poor print
  of any of these could break at the full load:

  | Load | Part | Safety factor |
  |---|---|---|
  | 25 N on one pedal (simulated riding peaks at 22 N while starting, a jammed wheel at 27 N) | crank | 2.7 |
  | Head servo at full force against a stuck wheel | handlebars | 2.7 |
  | 30 N up and 15 N sideways on one side wheel | side-wheel bar | 2.1 |
  | Riding into a wall, 40 N | fork | 1.6 |

- **Not checked:** the frame, saddle, pedals and wheels under load, screws in plastic, wear, repeated loads, and landing on
  a pedal, which without the side wheels would probably break a crank.

`source/` holds the CAD source as Partdown text files, one per part, with `main.asm.txt` putting them together.
