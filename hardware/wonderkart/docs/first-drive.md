# First drive

**Not tried on a robot yet.** Written against version 63 of the robot's local interface. Do the
[wiring tests](wiring.md) first. Keep a hand near the duck, clear the floor for 1 m round the track, keep it away from
stairs, and leave the gamepad and the robot's control page idle. Ctrl-C ends every command, and both feet come off the
pedals, which brakes the kart. If the program or the Wi-Fi fails, the same should happen within about a second. The
kart's own switch is on its back.

The duck does not climb in or out. A person sets it in the seat and lifts it out again. The program's part is to keep
still until it is safe to set off, to stop by itself, and to keep still afterwards.

**Use a level floor.** The kart has no parking brake. With both feet off the pedals its motors only resist turning, so on
a slope it creeps: about 1 cm a second on a 2 degree slope in simulation, and faster on a steeper one.

## Copy the program

On your computer, in this repository:

```bash
uv run python -m mjlab_microduck.wonderduck.kart.pose drive.onnx
ssh <user>@<robot> mkdir -p wonderduck
scp -r src/mjlab_microduck/wonderduck/kart src/mjlab_microduck/wonderduck/soccer <user>@<robot>:wonderduck/
scp drive.onnx <user>@<robot>:
ssh <user>@<robot>
```

`drive.onnx` is not a trained policy. It is a small calculation that holds the legs in the driving pose and moves the feet.
The robot needs Python 3 with numpy.

## Get the duck into the kart

1. `python3 -m wonderduck.kart.robot install` puts `drive.onnx` in the slot of the robot's sitting policy. The robot
   remembers this over a restart. **Until you uninstall it, don't let the duck sit down anywhere else.** It would throw
   its legs forward and fall on its back.
2. Turn off [getting mad when picked up](../../../experiments/picked-up/README.md) if you use it.
3. Hold the duck up by its body with its legs free, and run `python3 -m wonderduck.kart.robot seat`. After five seconds
   the legs move forward. Keep fingers away from the knees and hips.
4. With the kart switched off, set the duck in the seat, feet in front of the pedals, and close the strap. It should be
   snug. The cables and the charging port must stay free.

## Teach the kart its pedals

Put the kart on a block so that all four wheels are in the air. Switch it on, hold BOOT for a second and let go, and at
once run:

```bash
python3 -m wonderduck.kart.robot pedals --hold 1.5
```

The duck presses the left pedal, then the right one, then both. Do it once more without BOOT: the left wheel should turn,
then the right one, then both. If a foot doesn't press far enough, move the duck forward in the seat and learn again.

## Lay the track

- **Green tape** for the home lane, about 24 mm wide, on a plain, hard floor. Corners no tighter than 35 cm radius. The
  simulated circuit is 3.4 x 2.0 m, and a plain oval works too.
- **Blue tape** for overtaking, 30 cm to the outside, all the way round. Drive counterclockwise,
  so that the blue line is on the duck's right. You need it only for racing.
- Even light, and no green, blue or magenta things near the track.

Then teach it the colours in your light. Set the kart so that the colour fills the middle of the camera's view, and run
`learn-home`, `learn-passing` and `learn-plate`.

## Drive

1. `python3 -m wonderduck.kart.robot watch` moves nothing. Set the kart on the track and check that it reports many
   points for the home line, and "kart at" the right place when another kart stands ahead.
2. Set the kart on the green line, pointing along it, counterclockwise, with at least 60 cm free in front. Run
   `python3 -m wonderduck.kart.robot drive --pace .5 --seconds 20` and take your hands away.
3. **It sets off by itself.** First it must see the line under it, see nothing close in front, and feel the kart stand
   untouched for five seconds (`--countdown`). It prints what it is waiting for, then "setting off in ... s". Touching or
   turning the kart starts the count again. If it has not set off after 30 seconds, it gives up and says why. It pulls
   away gently and takes about a second and a half to reach full speed.
4. Walk beside it. After the seconds you gave, it slows down along the line, takes both feet off the pedals and stops,
   within about 45 cm. It then prints that it is parked.
5. **Lifting it out:** wait for "parked", switch the kart off at its back, open the strap and lift the duck straight up.
   Once parked, the feet stay off the pedals whatever the kart feels or the camera sees.
6. Raise `--pace` toward 1 once it follows the line cleanly.

It also stops by itself, with both feet off the pedals, if it tilts, if the camera or the robot's state stops, or if it
loses the line. A lost line makes it stop and look left and right; after six seconds without the line it stays parked.

If it weaves, lower the pace. If it pulls to one side, teach the pedals again.

**When racing**, the duck turns its head as far as 109 degrees to the left and tips it, to see the floor behind the kart
before it moves back in front of the one it passed. Whether the real robot's software lets the head go that far has not
been checked. If it doesn't, the duck should simply stay in the outside lane. Before the first race, hold the kart still,
turn the head there by hand with the robot switched off, and check that nothing touches the body or the backrest.

## Afterward

Unstrap the duck, hold it up with its legs free and run `python3 -m wonderduck.kart.robot stand`. Set it on its feet, then
run `python3 -m wonderduck.kart.robot uninstall`, so that it sits down normally again.
