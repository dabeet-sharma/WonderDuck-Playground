# A skateboard for WonderDuck

A small printed skateboard that the duck stands on sideways and steers by leaning. Leaning the deck turns both axles, as on
a real board, and a soft printed spring brings them back to straight.

![The board from above and below](renders/views.png)

**Status: ridden in simulation, not yet built.** Nothing has been printed or tried on a real WonderDuck. How it rides, and
how well, is in [the experiment](../../experiments/skateboard/README.md). Have someone qualified check the design before you
use it.

## Parts to buy

| Part | Count | Where |
|---|---|---|
| 623ZZ bearing, 3 x 10 x 4 mm | 8 | two in each wheel |
| M3 x 65 socket head screw, steel, class 8.8 | 2 | axles |
| M3 x 20 socket head screw | 2 | the pivots that let the axles turn |
| M3 lock nut | 4 | one on each screw |
| Grip tape or thin grippy rubber, 0.8 mm, 60 x 168 mm | 1 | on top, so the feet don't slide |

## Printing

About 66 g of PETG and 16 g of TPU 95A. No supports. [`print/`](print) holds two plates as 3MF for a 256 mm bed, one for each
plastic, with every part turned the right way and its own walls and infill. The STL files hold the same parts one by one, laid
flat for the bed, in millimetres.

| Part | Print | Plastic | Walls, infill |
|---|---|---|---|
| `deck` | 1 | PETG | 4, 40 %, top side down |
| `hanger` | 2 | PETG | 5, 60 % |
| `spacer` | 4 | PETG | 3, 100 % |
| `wheel` | 4 | TPU | 6, 100 % |
| `spring_1.6` | 2 | TPU | 4, 100 % |
| `spring_1.2`, `spring_2.0` | 2 each, not on the plates | TPU | 4, 100 % |

Print one wheel first. The bearings should press in by thumb and stay there. If not, change `seat` in
`source/wheel.part.txt`, or scale the wheel slightly in the slicer.

## Assembly

1. Press a bearing into one side of each wheel, drop in a spacer, and press in the second bearing.
2. Slide a lock nut into the slot in the side of each block under the deck.
3. Lay a 1.6 spring in each round pocket, ears in the side notches. Push the hanger's six-sided end through the spring.
4. Fit an M3 x 20 screw from below into the hidden nut. Tighten it only until the hanger has no play. It must still swing
   back by itself.
5. Put an M3 x 65 screw through a wheel, the hanger and the other wheel, and fit a lock nut. The wheels must spin freely.
6. Stick on the grip tape and trim it to the edge.
7. **Choose the spring.** Hold the board so that a pivot screw lies level and hang a weight on the end of that axle. The
   axle should reach its stop at about 200 g, and anywhere from 120 to 320 g is inside the range that was simulated. If it
   takes less, use the 2.0 spring. If it takes more, use the 1.2 one. Use the same spring at both ends.
8. Lean the deck fully both ways. No wheel may touch it.

## What was checked, and how

Everything here comes from calculation or simulation.

- **Clearance.** With one axle turned fully, the closest wheel is 1.1 mm from the deck. Nothing overlaps apart from the
  spring, which is meant to bend.
- **Strength**, for a typical PETG print, one part at a time. A safety factor of 1 means it is about to break:

  | Load | Part | Safety factor |
  |---|---|---|
  | A hand pressing on the middle, 150 N | deck | 2.3 |
  | An axle pushed hard against its stop, 150 N | deck | 2.9 |
  | Falling off a table onto one axle end, 100 N | hanger | 5.2 |

- **It is not for people.** Nobody should stand on it, and it will slip away under a foot, so don't leave it on the floor.
- **Not checked:** wear, repeated loads, the screws and nuts in plastic, how well the bearings hold in the wheels, and how
  easily it rolls. The spring's stiffness depends on the TPU and is only an estimate, hence step 7.

`source/` holds the CAD source as Partdown text files, one per part, with `main.asm.txt` putting them together.
