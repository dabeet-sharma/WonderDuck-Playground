// WonderDock charge cutoff for an ESP32-C3, an INA219 current sensor and a 5 V relay module (active high).
// Wiring: see ../../docs/wiring.md. Library: Adafruit INA219.
#include <Wire.h>
#include <Adafruit_INA219.h>
#include "cutoff.h"

constexpr int RELAY_PIN = 4, LED_PIN = 5, SDA_PIN = 6, SCL_PIN = 7;
Adafruit_INA219 ina;
Cutoff cutoff;

void setup() {
  digitalWrite(RELAY_PIN, LOW);
  pinMode(RELAY_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  Serial.begin(115200);
  Wire.begin(SDA_PIN, SCL_PIN);
  ina.begin();                       // default range: 32 V, 3.2 A
}

void loop() {
  static uint32_t last_log = 0;
  Wire.beginTransmission(0x40);
  const bool ok = Wire.endTransmission() == 0;
  const float amps = ok ? ina.getCurrent_mA() / 1000.0f : 0.0f;
  const float volts = ok ? ina.getBusVoltage_V() : 0.0f;   // contact side: relay output goes through the sensor
  const uint32_t now = millis();
  cutoff.update(now, amps, volts, ok);
  digitalWrite(RELAY_PIN, cutoff.relay ? HIGH : LOW);
  // Off: waiting. On: charging. Slow blink: full. Fast blink: fault, unplug and check.
  const DockState s = cutoff.state;
  digitalWrite(LED_PIN, s == DockState::Charging || (s == DockState::Done && now % 2000 < 200) || (s == DockState::Fault && now % 200 < 100));
  if (now - last_log >= 1000) { last_log = now; Serial.printf("%lu,%d,%d,%.3f,%.2f\n", (unsigned long)now, (int)s, (int)cutoff.relay, amps, volts); }
  delay(50);
}
