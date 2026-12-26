# Wiring

This charges a lithium battery. Have someone qualified check it before use. Work with the charger unplugged and the
duck's lead disconnected.

## Tail (on the duck)

```
red strip   -> SM74611 anode, cathode -> fuse 2.5 A -> plug centre (+)
black strip ---------------------------------------- -> plug outer  (-)
```

- Red goes on the duck's own left, the side its charging port opens to.
- The fuse sits right at the plug. The battery is live at that plug, so everything after it needs protection.
- Insulate every joint. Nothing bare may touch the duck.

**Test it before it is taped on.** With the duck switched off, plug the lead in and measure across the two strips.
It must read close to 0 V. A steady 6 to 8.4 V means the diode is backward: unplug at once and turn it round.
A meter can show a small drifting voltage from the diode's tiny leakage. If in doubt, put a 10 kohm resistor across the
strips and measure again.

## Dock

```
socket centre (+) -> fuse 2.5 A -+-> relay COM, relay NO -> INA219 VIN+, VIN- -> red spring
                                 +-> buck converter IN+ (5 V out: ESP32 5V, relay VCC)
socket outer  (-) -+-> black spring
                   +-> buck converter IN-, ESP32 GND, relay GND, INA219 GND
```

| ESP32-C3 pin | Goes to |
|---|---|
| GPIO 4 | relay input, with 10 kohm to GND so it stays off during start-up |
| GPIO 5 | LED through 330 ohm to GND |
| GPIO 6 | INA219 SDA |
| GPIO 7 | INA219 SCL |
| 3V3 | INA219 VCC |

- Facing the dock's mouth, red is on your right.
- Use the relay's normally open contact, so a dock without power is off.
- Set the converter to 5.0 V before connecting the ESP32.
- Don't connect USB and the converter to the ESP32 at the same time, unless the board is made for it.

## What the cutoff does

It switches on for 0.3 s every 2 s. If more than 0.05 A flows, a duck is there and it stays on.

| It switches off when | Then |
|---|---|
| less than 0.25 A flows for 5 minutes | full: waits until the duck has left |
| 120 minutes have passed | the same |
| no current flows for 1.5 s | the duck has left: probes again |
| more than 2.6 A, reverse current, or under 5 V while current flows | fault: off until power is cycled |
| the current sensor stops answering | the same |

LED: off is waiting, on is charging, a slow blink is full, a fast blink is a fault.

- **A duck left switched on** draws current itself. It may never fall below 0.25 A, so then the 120-minute limit ends
  the charge. Measure the idle draw and set `taper_a` in `cutoff.h`.
- **If the relay sticks closed,** only the charger's own 8.4 V limit and the battery's protection board are left. That is
  no worse than the plain charger, but don't leave it charging unattended.

## Test the dock with no duck

1. Plug in the charger. The springs should show only a short pulse every 2 seconds.
2. Put a 10 ohm, 10 W resistor across the springs. It should switch on and read about 0.8 A. It gets hot.
3. Take it away. The dock should go back to probing within 2 seconds.
