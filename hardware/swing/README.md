# A swing for WonderDuck

A tabletop swing with a printed seat. The duck sits in the seat with a strap around its body and pumps itself up with its
legs and head.

![The swing from four sides](renders/views.png)

**Status: tried in simulation, not yet built.** Nothing has been printed or tried on a real WonderDuck. How it swings, and
how to run it, is in [the experiment](../../experiments/swing/README.md). Have someone qualified check the design before you
use it.

The frame is 87 cm long, 59 cm wide and 79 cm high. The seat swings about 45 cm forward and back, so clear a metre on both
sides.

## Parts to buy

| Part | Count | Where |
|---|---|---|
| Round wooden dowel, 16 mm, 1 m | 7 | frame |
| M3 x 20 socket head screw and M3 nut | 4 each | seat hoop to seat back |
| Pan head wood screw, 3 x 12 mm | 16 | printed joints to the dowels |
| Braided cord that hardly stretches, 2 mm | 4 m | four cords of about 75 cm, and a tether |
| Hook-and-loop strap, 16 mm wide, 40 cm | 1 | around the duck's body |
| Thin foam, 1 mm | a piece of 45 x 100 mm | between the duck and the seat |
| Water bottle, 0.5 l, filled | 2 | weights, one on each floor rail |

Saw the dowels into one crossbar of 576 mm, four legs of 810 mm and two floor rails of 860 mm.

## Printing

About 500 g of PETG. No supports. [`print/`](print) holds three plates as 3MF for a 256 mm bed, with every part turned the
right way and its own walls and infill. The STL files hold the same parts one by one, laid flat for the bed, in millimetres.

| Part | Print | Walls, infill |
|---|---|---|
| `seat_hoop` | 1 | 6, 100 %, top side down |
| `seat_back` | 1 | 6, 100 %, on its back |
| `cord_hanger` | 2 | 5, 60 % |
| `cord_runner` | 4 | 4, 100 % |
| `top_corner` | 2 | 4, 20 % |
| `foot` | 4 | 4, 20 % |

Print one foot first. A dowel should slide in by hand without wobbling. If it does not, change `play` in the source files of
the foot, the top corner and the cord hanger.

## Assembly

1. **Seat.** Press the nuts into the pockets on the front of the seat back. Screw the hoop on from behind. No screw may stick
   out toward the duck. Stick on the foam.
2. **Crossbar.** Slide both cord hangers onto the crossbar, eyes down. Push a top corner onto each end.
3. **Sides.** Push the legs into the top corners and the feet onto the legs. Push each floor rail in last, from outside
   through one foot into the other.
4. Stand the frame on a flat floor. Set the hangers 184 mm apart, centred. Drill 2 mm pilot holes into the dowels through
   all the printed screw holes, and put in the wood screws.
5. **Cords.** Tie one end of each cord to a hanger's eye with a bowline, two cords to each eye. Tied cords matter: a single
   cord running through the eye lets the seat tip over. Pass the other end through a runner, down through a corner of the
   hoop, back up through the runner's other hole, and tie a stopper knot.
6. **Level it.** Slide the runners until each cord is 42 cm from eye to hoop and the hoop is level. Then knot each cord
   above its runner so that it cannot slip.
7. **Weights.** Strap a full water bottle to the middle of each floor rail, on the outside.
8. **Test it without the duck.** Hang 3 kg in the seat for a minute. Then swing 1 kg by hand to about 50 degrees. Nothing
   may crack, slip or lift.
9. **Duck.** Sit the rear of its body on the pan, behind the lip. Run the strap through both slots and around the body, away
   from the legs. Pull it snug. Tie a loose tether from the duck's body to the crossbar, long enough to stay slack during a
   swing and short enough to stop the duck before the floor.
10. **Taking it off.** Wait until the robot program says that the duck is holding still. Steady the seat with one hand, undo
    the tether and the strap, and lift the duck up and forward over the lip. How it starts and stops is described in
    [the experiment](../../experiments/swing/README.md#getting-on-and-off).

## What was checked, and how

Everything here comes from calculation or simulation.

- **Clearance.** No parts overlap. In 100 simulated rides, the pumping legs and head barely ever touched the seat.
- **Tipping.** From the simulated pull of the cords, the frame alone holds about 1.5 times what would tip it at full swing,
  and about 2.4 times with 1 kg of weights. So don't leave out the bottles. On a slippery floor, put something grippy under
  the feet.
- **Strength**, for a typical PETG print, one part at a time. A safety factor of 1 means it is about to break:

  | Load | Part | Safety factor |
  |---|---|---|
  | One front corner carrying 30 N, about twice the peak pull of all four cords | seat hoop | 2.3 |
  | A hand pressing on the pan, 60 N | seat back | 2.8 |
  | 100 N on one eye | cord hanger | 21 |

  A badly bonded print came out just below 1 for the hoop and the seat back, so print them slowly and hot, and replace them
  if a layer opens.
- **It is not for people or pets**, and it is not a toy for small children.
- **Not checked:** how well the strap holds, wear in the cords and eyes, repeated loads, and the wood screws.

`source/` holds the CAD source as Partdown text files, one per part, with `main.asm.txt` putting them together.
