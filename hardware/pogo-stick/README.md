# A pogo stick for WonderDuck

A small printed pogo stick with a steel spring inside. The duck stands on two pegs, with a strap over each foot.

![The pogo stick from four sides](renders/views.png)

**Status: tried in simulation, not yet built.** Nothing has been printed or tried on a real WonderDuck. How the duck bounces
on it is in [the experiment](../../experiments/pogo-stick/README.md). Have someone qualified check the design before you use
it.

It stands 21 cm high, 14 cm wide, and weighs about 150 g with its screws and straps. The soles are 106 mm above the floor. The rod slides
45 mm into the tube.

Nothing but the straps ties the duck to the stick, and that is on purpose. The duck stays up by swinging the stick under
itself while it is in the air, so a clip to its body would make it fall. The handlebar is there for looks, and for a hand
to catch the duck by. The duck cannot get on or off by itself: a person straps it on, holds it by the handlebar until it
stands, and lifts it off after it has stopped.

## Parts to buy

| Part | Count | Where |
|---|---|---|
| Compression spring: 1.2 mm steel wire, 15 mm outside, 65 mm long, about 0.8 N/mm, can be squeezed by 48 mm | 1 | inside the tube |
| Square aluminium tube, 8 x 8 mm, 1 mm walls, 80 mm long | 1 | the rod |
| Dowel pin, 3 x 16 mm and 3 x 24 mm | 1 each | rod to piston, rod to foot |
| M3 x 14 countersunk screw and M3 nut | 4 each | lower tube to the pegs |
| M3 x 20 screw and M3 lock nut | 2 each | handlebar to its block |
| Hook-and-loop strap, 12 mm wide, 20 cm | 2 | over the feet |
| Dry silicone or PTFE grease | a little | piston and rod |

Drill a 3 mm hole through the rod 5 mm from each end, both from the same side.

A spring between 0.65 and 0.9 N/mm fits what the policy was trained on. A softer one hits the end stop, and a stiffer one
needs more push than the legs may have.

## Printing

About 105 g of PETG and 21 g of TPU. No supports. [`print/`](print) holds two plates as 3MF for a Bambu P1S, with every part
turned the right way and its own walls and infill. The STL files hold the same parts one by one.

| Part | Material | Walls, infill |
|---|---|---|
| `pegs-and-tube` | PETG | 5, 70 %, pegs on the bed |
| `lower-tube` | PETG | 5, 60 %, flange on the bed |
| `handlebar` | PETG | 4, 100 %, lying flat |
| `piston` | PETG | 5, 100 % |
| `foot` | TPU | 4, 50 %, sole on the bed |

Print the lower tube and the piston first. The rod and the piston should slide by their own weight without rattling. If
they don't, change `rod_hole` or `d` in the source files.

## Assembly

1. **Rod.** Push the piston onto one end of the rod and pin it with the short pin. The pin must not stick out.
2. Grease the rod and drop it into the lower tube from the flange side, so that the piston rests in the cone.
3. **Foot.** Press the foot onto the end that sticks out and drive the long pin through.
4. **Spring.** Stand the spring on the piston. Put the pegs over it, press down, and fasten the four screws from above with
   the nuts below the flange. The spring pushes with only about 2 N here.
5. **Handlebar.** Screw it to the front of its block, nuts at the back.
6. **Test it without the duck.** Press it down fully twenty times. It must slide back freely, and nothing may crack.
7. **Duck.** Set the feet on the pegs, toes to the handlebar, heels level, and pull a strap snug over each foot. The
   stick's tube must stand right below the body.

## What was checked, and how

Everything here comes from calculation or simulation.

- **Clearance.** No parts overlap, and the rod slides its whole way without touching anything but its guides.
- **Strength**, for a typical PETG print, one part at a time. A safety factor of 1 means it is about to break:

  | Load | Part | Safety factor |
  |---|---|---|
  | A hard landing on one peg only, 60 N | pegs and tube | 3.5 |
  | A hand catching the bar with 20 N, forward or back | block on the pegs | 2.0 |
  | The same | handlebar | 3.1 |

  In 500 simulated runs, falls and shoves included, a foot never pressed or pulled with more than 37 N. The middle run peaked
  at 14 N, or 23 N on a slippery floor.

  A badly bonded print could break at about 0.6 of the 20 N on the block, so print it slowly and hot, and catch the duck
  under its body when you can.
- **Not checked:** wear and jamming of the sliding rod, thousands of repeated landings, the spring's life, and how well the
  straps hold.
- Keep fingers away from the gap between the foot and the tube. It closes 45 mm on every bounce.
- It is made for a robot of about 0.8 kg. It is not a toy for children.

`source/` holds the CAD source as Partdown text files, one per part, with `main.asm.txt` putting them together. The
strength tests are there too.
