# Wiring

Have someone qualified check it before use. Take the cells out while you work. NiMH cells can push enough current
through a short circuit to burn a wire, so fit the fuse first.

```
battery (+) -> fuse 3 A -> switch -+-> DRV8833 VIN
                                   +-> ESP32 5V
                                   +-> 100 kohm -+-> GPIO 3
                                                 +-> 100 kohm -> GND
battery (-) -+-> DRV8833 GND
             +-> ESP32 GND, both sensors' GND
```

The 470 µF capacitor goes across VIN and GND at the DRV8833, with its stripe to GND.

| ESP32-C3 pin | Goes to |
|---|---|
| GPIO 0 | left Hall sensor, output |
| GPIO 1 | right Hall sensor, output |
| GPIO 3 | the middle of the two resistors |
| GPIO 4, 5 | DRV8833 AIN1, AIN2: left motor |
| GPIO 6, 7 | DRV8833 BIN1, BIN2: right motor |
| GPIO 0 and GPIO 1, each | also 100 kohm to GND, so that a loose sensor wire reads as zero |
| 3V3 | both Hall sensors' supply, and SLEEP on the DRV8833 if your board has that pin |

- Left and right are the duck's own, as it sits in the kart.
- **Feed the sensors from 3V3, not 5V.** Their output would otherwise be too high for the ESP32.
- Twist each motor's two wires together and keep them away from the sensors' wires.
- **Never connect USB while the switch is on.** Both would feed the 5V pin. Take the kart's battery out or switch it off
  before you load the program.
- **Put a 0.5 A resettable fuse in one wire of each motor.** Driving takes about 0.2 A for each, with short peaks up to
  about 0.6 A in simulation. A blocked wheel takes about 1.2 A, which would overheat the motor in its plastic bay, and the
  3 A fuse at the battery would not stop that. The small fuse gets warm and lets go within seconds, and works again when it
  has cooled. Keep it off the plastic. Even so, don't hold a wheel.

## Load the program

`electronics/wonderkart_drive/wonderkart_drive.ino`, with the Arduino IDE, the board package "esp32 by Espressif"
version 3, and the board "ESP32C3 Dev Module" with "USB CDC On Boot" enabled. It needs no libraries. Its pedal logic is
tested on a PC, and the whole program compiles for this board with version 3.3.13 of the package, without warnings
(about 0.3 MB of the 1.2 MB there is room for). It has never run on a board, so expect to fix small things.

## Test it on the table

Wheels in the air.

1. Switch on. The LED blinks twice, pauses, and repeats: the pedals have not been learned yet. Nothing turns.
2. Hold BOOT for a second and let go. The LED blinks fast. Wait one second, then press both pedals fully by hand and let
   go, within eight seconds. The LED now stays on.
3. Press the left pedal: the left wheel turns forward, faster the further you press. If it turns backward, swap that
   motor's two wires. If the right wheel turns, swap the two sensor wires.
4. The same on the right.
5. Pull off one sensor's output wire. Both wheels must stop. If they don't, check that sensor's 100 kohm resistor.
6. If the learning fails (two short blinks again), the magnet is too far from the sensor or the wrong way round. The
   voltage should fall when the pedal is pressed. It is printed on the USB port: time, left and right sensor, left and
   right power, battery.

| LED | Meaning |
|---|---|
| steady | ready |
| fast blink | learning the pedals |
| slow blink | battery empty, below 4.0 V; charge it, then switch off and on |
| two short blinks | pedals not learned, a loose sensor or a stuck pedal |

A pedal that is down when the kart is switched on does nothing until it is released. A pedal held still for 5 seconds
counts as stuck and stops both wheels until it is released. That also ends the drive if the robot's software crashes
with a foot on a pedal.
