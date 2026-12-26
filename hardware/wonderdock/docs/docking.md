# Docking on its own: the plan

None of this is written yet. It follows MicroDock's
[routine](https://github.com/Vottivott/microduck-playground/tree/main/hardware/microdock-v3/routine), whose authors say
it had not run on a robot yet either.

## The sequence

1. **Decide:** battery percentage low, from `robot.health`.
2. **Find the tag** and walk along the dock's axis to about 200 mm out. Too far off the axis: back off and try again.
3. **Turn round,** always the same way, so its sideways drift repeats and can be calibrated out.
4. **Sit,** with the sit policy.
5. **Scoot back** at about 5 cm/s, holding the heading, for 12 s at most.
6. **Check:** the battery voltage has risen. The duck has no other sign that it is charging. If not, scoot out, try again.
7. **Rest** without pushing off the contacts, until the voltage says full or 120 minutes pass.
8. **Leave:** scoot forward clear of the mouth, stand, and walk off.

## What has to be made

| Piece | Where it comes from | Needs |
|---|---|---|
| Walk, sit and stand policies | training tasks already in this repository | training, or Hiwonder's own policies |
| Scoot policy, both directions | new task: the sit/stand task with a small forward and turn command while seated | training on a GPU |
| Tag to position | MicroDock's client | 48 mm tag, the new dock dimensions, a calibration of the duck's camera |
| Robot interface | MicroDock's client; WonderDuck's `robotd` speaks the same kind of messages, at an older version | porting and a stand-in for tests |

## Targets

- **Scoot:** arrive within 15 mm sideways and 5 degrees of straight. The mouth takes more, but not always both at once.
- **The turn is the main risk.** In MicroDock's simulations it drifted sideways by up to 43 mm. The mouth takes 25 mm, so
  the aim has to be calibrated on the real robot.
- **In simulation:** at least 95 of 100 random starts connect, and the connection holds for 60 s of rest.
- **Then on the robot:** 10 docks in a row by hand start, before it is allowed to decide for itself.
