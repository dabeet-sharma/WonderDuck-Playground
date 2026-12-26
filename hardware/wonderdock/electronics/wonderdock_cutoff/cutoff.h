// WonderDock charge cutoff: pure logic, no Arduino calls, so it can be tested on a PC.
// The relay is normally open. It closes only for short probes and while a duck is charging.
#pragma once
#include <stdint.h>

struct CutoffLimits {
  float present_a = 0.05f;               // more than this during a probe: a duck is on the contacts
  float taper_a = 0.25f;                 // charging is finished below this ...
  uint32_t taper_ms = 5UL * 60 * 1000;   // ... for this long
  uint32_t max_ms = 120UL * 60 * 1000;   // and always stops after this long
  float fault_a = 2.6f;                  // more than the 2 A charger should ever give
  float short_v = 5.0f;                  // a 2S pack holds the contacts well above this; a coin across them doesn't
  uint32_t probe_every_ms = 2000, done_probe_ms = 30000, probe_len_ms = 300;
  uint32_t lost_ms = 1500;               // no current for this long while charging: the duck has left
};

enum class DockState : uint8_t { Probe, Charging, Done, Fault };

class Cutoff {
 public:
  explicit Cutoff(CutoffLimits l = {}) : lim(l) {}
  DockState state = DockState::Probe;
  bool relay = false;

  // Call about 20 times a second. sensor_ok is false if the current sensor stops answering.
  void update(uint32_t now, float amps, float volts, bool sensor_ok) {
    if (state == DockState::Fault) { relay = false; return; }          // stays off until power is cycled
    if (!sensor_ok || (relay && (amps > lim.fault_a || amps < -0.2f || (amps > lim.present_a && volts < lim.short_v)))) { state = DockState::Fault; relay = false; return; }
    if (state == DockState::Charging) return charging(now, amps);
    const uint32_t gap = state == DockState::Done ? lim.done_probe_ms : lim.probe_every_ms;
    if (!relay) {
      if (now - edge >= gap) { relay = true; edge = now; }
    } else if (now - edge >= lim.probe_len_ms) {
      const bool here = amps > lim.present_a;
      relay = false; edge = now;
      if (state == DockState::Done) { if (!here) state = DockState::Probe; }   // recharge only after the duck has left
      else if (here) { state = DockState::Charging; relay = true; start = seen = high = now; }
    }
  }

 private:
  void charging(uint32_t now, float amps) {
    if (amps > 0.02f) seen = now;
    if (amps > lim.taper_a) high = now;
    if (now - seen >= lim.lost_ms) finish(now, DockState::Probe);
    else if (now - high >= lim.taper_ms || now - start >= lim.max_ms) finish(now, DockState::Done);
  }
  void finish(uint32_t now, DockState s) { state = s; relay = false; edge = now; }
  CutoffLimits lim;
  uint32_t edge = 0, start = 0, seen = 0, high = 0;
};
