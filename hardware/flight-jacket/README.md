# Flight jacket: a winged rig the WonderDuck walks into and flies

The duck finds the rig by its tag, backs in and sits down. A pin slides through a loop on the duck's tail and locks it
in. Three fans lift duck and rig to 0.8 m, carry them 1.5 m forward and set them down again. The pin opens, and the duck
stands up and walks away. Nobody lifts the duck in or out.

| The rig | In flight |
|---|---|
| ![The rig from four sides](renders/views.png) | ![A simulated WonderDuck flying in the rig](renders/flying.jpg) |

[Video of one simulated trip](media/trip.mp4), at twice the real speed.

**Status: a concept that works in simulation only. Nothing has been built, bought or flown.** 85 of 100 simulated
trips from random starts went the whole way, from walking in to walking away. The fans' strength is partly assumed, a
stopped fan brings the rig down, and propellers can injure, so read [what is assumed](#what-is-assumed) and
[when a fan stops](#when-a-fan-stops) first. Have someone who knows multicopters check the design before anything is
built or flown.

## How it works

- **The seat** is the throat of the [WonderDock](../wonderdock/README.md), standing on a thin floor plate. The duck
  wears the same tail for charging and for flying, and gets in with the dock's routine and the walking and sitting
  policies it ships with. No policy was trained.
- **The floor plate** is under the duck's feet and seat, so in flight the duck's weight rests on the rig and doesn't
  hang from the lock. Its front edge slopes down to the ground.
- **The lock** is a tapered pin that a small servo pushes sideways through a loop on top of the tail. Its tip finds the
  loop, and the taper then pulls the tail into place. A switch under the tail tells the rig that the duck is fully
  back and down. The fans are meant to start only when the switch is pressed and the pin is through.
- **Two 7-inch fans in the wings** turn opposite ways and carry about four fifths of the weight. They sit left and
  right of the seated duck, close to the balance point.
- **A 5-inch fan on a tail boom** carries the rest and leans sideways on a servo to turn the rig, the way a
  helicopter's tail rotor keeps it from spinning.
- **The feathered wings** are thin printed sheets above and outside the wing fans. They are for looks and don't lift.
  A wing of about a metre that could carry this weight would have to fly at about 50 km/h.
- **Guards** go round each propeller, with grilles above and below whose gaps are 8 mm. They are meant to keep fingers
  and the duck away from the blades. They are not meant to stop a broken blade.
- **The rig's own flight computer** flies it. It holds the rig level, follows a fixed plan (up, forward, down) and stops
  all fans when the rig tips more than 40 degrees. A range finder with optical flow under the rig is meant to tell it
  its height and drift. The duck is a passenger for now: it can't steer yet.
- **The sign** behind the seat carries the dock's AprilTag (36h11, id 0, 80 mm) at the dock's height.

The rig weighs about 1.3 kg and the duck with its tail about 0.83 kg, so the fans lift about 2.1 kg. It is 1.0 m wide
over the wings and 0.56 m long.

## What the simulation shows

Each trip starts with the duck 0.4 to 1 m from the rig, up to 45 degrees off its axis and facing anywhere, with
simulated camera, odometry and servo errors. Each flight draws its own fan strengths, delays, sensor errors and weight
error, and meets a 3 m/s gust from the side.

| Check | Result | Limits |
|---|---|---|
| Whole trips: seated, locked, flown, landed upright, unlocked, standing clear of the rig | 85 of 100 | simulation, with guessed sensor errors |
| Getting in | seated and ready for the lock in 86 of 100, 53 of them at the first try; 12 gave up after five tries, standing in front of the rig; 2 fell over while lining up on the floor plate | same |
| The lock | the pin went through in 85 of 86, and stayed through in every flight, with the loop moving 2.8 mm at most; once the tail was 7.9 mm out, the pin missed the loop and the trip stopped there, on the ground | the pin, loop and switch are simple shapes with 2 mm of play |
| Flights | 85 of 85 flew the plan and landed upright: 0.80 to 0.83 m up, 1.5 m forward, tilted 7.2 degrees at most, set down at 0.33 to 0.58 m/s | assumed fan strength, see below |
| Hover | about 650 W (about 44 A) at 60 % of full thrust, so about 1.6 minutes on the 1500 mAh battery | assumed efficiency |
| Getting out | after all 85 flights the pin came out and the duck stood up and walked clear, ending 0.43 m or more in front of the seat | simulation |
| One fan stops in mid-air | in 24 flights (left wing fan or tail fan, with and without a safety line) the rig tipped past 40 degrees within a quarter of a second every time, and the computer stopped the other fans. See [below](#when-a-fan-stops) | simulation |
| The flight computer alone | 9 tests on a stand-in body with the weight of rig and duck pass | simulation |

The duck often needs more than one try to sit down well enough for the lock, and a whole trip took 84 s in the middle
case. A try that fails ends with the duck standing in front of the rig. The fans stay off until the duck is locked in,
so giving up and the two falls happened beside a rig that was switched off. An earlier set of 100 trips from other
starts, before the duck aimed 8 mm deeper into the seat, gave 83 whole trips, so that change made no clear difference.

To repeat them, with [Hiwonder's sit policy](https://huggingface.co/vplanes/wonderduck-policies) as `sitstand.onnx`:

```
python hardware/flight-jacket/sim/evaluate.py sitstand.onnx --trips 100 --first-seed 4000
python hardware/flight-jacket/sim/evaluate.py sitstand.onnx --trips 6 --first-seed 5000 --fan-failure
pytest tests/test_flight_jacket.py
```

Each simulated duck needs about 3 GB of memory. The results above are in [`sim/results/`](sim/results).

## What is assumed

- **The wing fans' thrust is assumed, not measured.** No thrust table was found for a 2807 motor with a 7-inch
  propeller on a 4-cell battery. Each is given 1.7 kg at full throttle, and the efficiency of a measured 5-inch set at
  the same load per disc area. If they are weaker, the rig may not fly at all.
- **The tail fan** uses its maker's table for a T-Motor P2306 KV2550 with a 5.1-inch propeller at 16.8 V.
- **The guards** are taken to cost a tenth of the thrust. Grilles this fine may cost more.
- **Weights** are estimates from the drawing and from shop listings.
- **The height and position sensor** is modelled as noise and a 60 ms delay, not as a real sensor over a real floor.
- **The computer's sense of level** is the simulator's own attitude with a fixed error of about a degree and some
  noise, and it is told where duck and rig balance. A real one needs a tuned filter and that balance point measured.
- **The air** is simple: thrust and torque at each fan, drag on the rig, and one factor for extra lift near the ground.
  The fans' wash on the duck and on the wings, and vibration, are left out.
- **The robot** is Hiwonder's model with their policies. None of this has run on a real WonderDuck.

Measure one wing motor on a thrust stand before buying the rest.

## When a fan stops

Three fans leave no spare. In simulation, one fan was stopped at 0.8 m in 12 free flights: the left wing fan in six and the
tail fan in six. Every time the rig tipped past 40 degrees within a quarter of a second, the computer stopped the other
fans, and the rig fell and ended on its side or upside down. The duck came out of the lock in 8 of the 12.

So treat it like any small multicopter without a spare motor:

- Fly it on an overhead safety line held by a helper, low, over something soft, with nobody near or under it. In
  simulation the line held the rig about 0.55 m up in 12 of 12 flights with a stopped fan, hanging at an angle. It did
  not save the duck: the lock let go every time, and in the three flights that were looked at closely the duck fell out
  of the tilted rig to the floor. A line to the rig keeps the rig off the duck and the floor, no more.
- The pin is there to keep the duck in the seat of a level rig, not to carry it. Pulled straight up it let go at about
  24 N in an earlier simulated test, and sideways at about 49 N. A lock that holds the duck when the rig tips or hangs
  is not designed yet.
- A fall from 0.8 m can break the duck, so fly lower than that over something soft.
- A cut-off on the radio that stops all fans is needed besides the computer's own.

## Parts and rough cost

Nothing has been bought. Prices are from shop listings at the time of writing and will have changed.

| Part | Count | About |
|---|---|---|
| 2807 brushless motor, 1700 KV (such as EMAX ECO II) | 2 | $24 each |
| 2306 brushless motor, 2550 KV (such as T-Motor P2306) | 1 | $29 |
| 7 x 4 inch and 5.1 x 4.3 inch three-blade propellers, bought and balanced, never printed | 2 + 1 | $10 |
| Flight controller with four motor drivers (such as SpeedyBee F405 V4 stack) | 1 | $70 |
| 4-cell 1500 mAh LiPo with XT60, and a balance charger | 1 + 1 | $31 + $52 |
| Radio and receiver | 1 + 1 | $71 + $19 |
| Range finder with optical flow | 1 | $32 |
| Remote ID module | 1 | $26 |
| 9 g metal gear servos, for the pin and the tail fan | 2 | $10 |
| Switch for the tail, 10 mm carbon tube, 2.5 mm plate, screws, wire, filament | | about $90 |

About $500 in all. The printed parts (seat, guards, wings, pod, brackets, pin, loop) are about 0.55 kg of PETG and PLA.

In the United States an aircraft over 250 g flown outdoors has to be registered and carry Remote ID. Check the rules
where you live.

## Files

- [`source/`](source): the CAD source, one text file per part, with `main.asm.txt` placing them. In millimetres,
  x ahead, y to the duck's left, z up from the ground.
- [`renders/`](renders): pictures of the drawn rig
- [`sim/rig_physics.py`](sim/rig_physics.py): the rig in MuJoCo, with the seat, the lock and the duck
- [`sim/flight.py`](sim/flight.py): the flight computer and the fans
- [`sim/trip.py`](sim/trip.py): one whole trip
- [`sim/evaluate.py`](sim/evaluate.py), [`sim/results/`](sim/results): the checks above
- [`sim/video.py`](sim/video.py): the video, drawn from `sim/rig_mesh.npz`, an export of the CAD source

There are no print files yet. The drawing is a concept: wall thicknesses, joints and the motor mounts haven't been
sized or stress-tested.

## Not done

- The duck doesn't steer. Head steering is planned.
- Nothing on a real robot: the tail switch, the lock's servo and the link between the duck and the flight computer
  exist only in simulation.
- Wiring, the flight controller's setup and its tuning.
- Getting in works less often than at the dock, because the lock needs the tail within a few millimetres, and in 2 of
  100 trips the duck fell over while lining up. A wider catch for the tail is the next thing to try.
- A lock that keeps the duck in a tipped or hanging rig.
- A rig that can land after losing a fan would need more fans.

The design is original, by [dabeet-sharma](https://github.com/dabeet-sharma), under
[CC BY-NC-SA 4.0](../../LICENSE-HARDWARE). The code is under [Apache-2.0](../../LICENSE). The seat and the way in come
from the [WonderDock](../wonderdock/README.md).
