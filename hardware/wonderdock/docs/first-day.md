# First-day checks

Everything here was taken from Hiwonder's files or guessed. Measure it on the real robot before building.

**Before wiring**

- [ ] The charger's plug: outer and inner diameter. Expected 5.5 x 2.1 mm.
- [ ] The charger's polarity and voltage with no load. Expected centre positive, 8.4 V. **Stop if either differs.**
- [ ] The duck's port, switched off: about 6 to 8.4 V, centre positive. It is expected to be live.
- [ ] Does the charger start without a battery on it? If not, the dock's electronics need their own 5 V supply.
- [ ] Ask Hiwonder whether it may charge while switched on. The manual doesn't say. The docking routine needs it.

**With the duck sitting**

- [ ] Height of the middle of the battery cover above the floor. The design expects 68 mm.
- [ ] Is the cover flat over 36 x 44 mm where the mount goes?
- [ ] With the plug in, does the left leg clear it while sitting down and standing up by hand?
- [ ] How far does the seat height differ between a full and an empty battery?

**First charge on the dock**

- [ ] Place the duck by hand, switched off, and stay with it.
- [ ] Current at the start, expected no more than 2 A.
- [ ] After 5, 15 and 30 minutes, feel the tail, the springs and the battery cover. Stop if any is too hot to hold.
- [ ] Battery voltage before docking and 1, 5 and 10 s after. The routine needs this rise to know it is connected.
- [ ] Idle current with the duck switched on, for `taper_a`.

Then follow [docking](docking.md#on-the-robot) to let it dock on its own.
