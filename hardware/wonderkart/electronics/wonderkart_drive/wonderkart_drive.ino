// WonderKart motor controller for an ESP32-C3 SuperMini, a DRV8833 driver and two SS49E Hall sensors.
// Wiring: see ../../docs/wiring.md. Board package: esp32 by Espressif, version 3. No libraries.
// Learn the pedals: hold the BOOT button for a second, feet off, then press both pedals fully within eight seconds.
#include <Preferences.h>
#include "pedals.h"

constexpr int HALL[2] = {0, 1}, BATTERY = 3, IN1[2] = {4, 6}, IN2[2] = {5, 7}, LED = 8, BUTTON = 9;
constexpr int PWM_HZ = 20000, PWM_BITS = 10, PWM_MAX = (1 << PWM_BITS) - 1;
PedalSettings settings;
Pedal pedal[2] = {Pedal(settings), Pedal(settings)};
Learner learner[2];
BatteryGuard guard(settings.empty_v);
Preferences store;

float volts(int pin) { return analogReadMilliVolts(pin) / 1000.0f; }

// Slow decay: one input high, the other switched. Both high brakes.
void drive(int side, float duty) {
  ledcWrite(IN1[side], PWM_MAX);
  ledcWrite(IN2[side], (uint32_t)lroundf((1.0f - duty) * PWM_MAX));
}

void setup() {
  for (int i = 0; i < 2; ++i) {
    ledcAttach(IN1[i], PWM_HZ, PWM_BITS);
    ledcAttach(IN2[i], PWM_HZ, PWM_BITS);
    drive(i, 0);
  }
  pinMode(LED, OUTPUT);
  pinMode(BUTTON, INPUT_PULLUP);
  Serial.begin(115200);
  store.begin("wonderkart");
  store.getBytes("left", &pedal[0].range, sizeof(PedalRange));
  store.getBytes("right", &pedal[1].range, sizeof(PedalRange));
}

void loop() {
  static uint32_t last = millis(), pressed_since = 0, last_log = 0;
  const uint32_t now = millis();
  if (now - last < 5) return;
  const float dt = min(now - last, (uint32_t)50) / 1000.0f;
  last = now;

  if (digitalRead(BUTTON) == HIGH) pressed_since = now;
  if (now - pressed_since > 1000 && !learner[0].running) for (auto& l : learner) l.start(now);
  const bool learning = learner[0].running;

  const float battery = 2.0f * volts(BATTERY);                    // through two equal resistors
  guard.update(now, battery);
  float seen[2];
  for (int i = 0; i < 2; ++i) {
    seen[i] = volts(HALL[i]);
    if (learner[i].update(now, seen[i], pedal[i].range) && pedal[i].learned())
      store.putBytes(i ? "right" : "left", &pedal[i].range, sizeof(PedalRange));
    // A loose sensor, a jammed pedal or one that was never learned stops both wheels, not one, so the kart doesn't spin.
  }
  const bool ready = pedal[0].learned() && pedal[1].learned() && pedal[0].ok && pedal[1].ok && !pedal[0].jammed && !pedal[1].jammed && !learning && !guard.empty;
  for (int i = 0; i < 2; ++i) {
    pedal[i].update(now, dt, seen[i], ready);
    drive(i, learning ? 0 : pedal[i].duty);
  }

  // Steady: ready. Fast blink: learning. Slow blink: battery empty. Two short blinks: learn the pedals or check the wires.
  const uint32_t t = now % 2000;
  const bool on = learning ? now % 200 < 100 : guard.empty ? t < 1000 : ready ? true : t < 100 || (t > 250 && t < 350);
  digitalWrite(LED, on ? LOW : HIGH);                             // this board's LED lights when the pin is low
  if (now - last_log >= 100) {
    last_log = now;
    Serial.printf("%lu,%.3f,%.3f,%.2f,%.2f,%.2f\n", (unsigned long)now, seen[0], seen[1], pedal[0].duty, pedal[1].duty, battery);
  }
}
