// WonderKart pedal logic: no Arduino calls, so it can be tested on a PC.
// Each pedal carries a small magnet towards a Hall sensor. The left pedal drives the left wheel, the right one the right.
#pragma once
#include <math.h>
#include <stdint.h>

struct PedalSettings {
  float dead = 0.12f, full = 0.95f;   // share of the learned travel where the motor starts, and where it is at full power
  float up_s = 0.3f, down_s = 0.1f;   // from off to full power, and back
  float low_v = 0.30f, high_v = 2.40f;// outside this a wire of the sensor is loose or shorted
  uint32_t stuck_ms = 5000;           // a pressed pedal that is this still for this long is jammed
  float empty_v = 4.0f;               // four NiMH cells at 1.0 V each
};

// What the learn button stores. `reach` is how far the magnet is, up to a factor that is the same for both numbers.
struct PedalRange { float zero_v = 1.65f, rest = 0, pressed = 0; };

class Pedal {
 public:
  explicit Pedal(PedalSettings s = {}) : set(s) {}
  PedalRange range;
  float duty = 0;                     // 0: the shorted motor brakes. 1: full power.

  // A magnet's field falls with the cube of its distance.
  static float reach(float volts, float zero_v) { return 1.0f / cbrtf(fmaxf(fabsf(volts - zero_v), 0.002f)); }
  bool learned() const { return range.rest > 0 && range.pressed > 0 && range.pressed < 0.93f * range.rest; }
  float travel(float volts) const { return (range.rest - reach(volts, range.zero_v)) / (range.rest - range.pressed); }

  void update(uint32_t now, float dt, float volts, bool allowed) {
    ok = volts > set.low_v && volts < set.high_v;
    float goal = 0;
    if (ok && learned()) {
      const float t = travel(volts);
      if (t < set.dead) { armed = true; moved = now; still = t; }
      if (fabsf(t - still) > 0.02f) { still = t; moved = now; }
      if (now - moved > set.stuck_ms) armed = false, jammed = true;
      if (t < set.dead) jammed = false;                            // drives again once it has been released
      if (armed && allowed) goal = fminf(fmaxf((t - set.dead) / (set.full - set.dead), 0), 1);
    }
    const float step = dt / (goal > duty ? set.up_s : set.down_s);
    duty += fminf(fmaxf(goal - duty, -step), step);
  }
  bool jammed = false;                // the sketch then stops both wheels, so that the kart doesn't spin
  bool ok = true, armed = false;      // a pedal that is already down at switch-on does nothing until it is released

 private:
  PedalSettings set;
  float still = 0;
  uint32_t moved = 0;
};

// Learning: motors off, feet off for the first second, then both pedals pressed at some time in the next eight.
class Learner {
 public:
  static constexpr uint32_t REST_MS = 1000, TOTAL_MS = 9000;
  void start(uint32_t now) { began = now; sum = 0; count = 0; best = 0; running = true; }
  bool running = false;
  // Returns true once, when done. `out` changes only if the pedal really moved.
  bool update(uint32_t now, float volts, PedalRange& out) {
    if (!running) return false;
    const uint32_t t = now - began;
    if (t < REST_MS) { sum += volts; ++count; return false; }
    const float rest = Pedal::reach(sum / count, out.zero_v), here = Pedal::reach(volts, out.zero_v);
    slow = best == 0 ? here : slow + 0.1f * (here - slow);        // so that one noisy reading isn't taken for the end
    if (best == 0 || slow < best) best = slow;
    if (t < TOTAL_MS) return false;
    running = false;
    if (best < 0.93f * rest) { out.rest = rest; out.pressed = best; }
    return true;
  }

 private:
  uint32_t began = 0;
  float sum = 0, best = 0, slow = 0;
  int count = 0;
};

// Stops both motors when the battery is empty, with a delay so that a hard start doesn't trip it.
class BatteryGuard {
 public:
  explicit BatteryGuard(float empty) : limit(empty) {}
  bool empty = false;
  void update(uint32_t now, float volts) {
    if (volts > limit) since = now;
    if (now - since > 3000) empty = true;                         // until it is switched off and on
  }

 private:
  float limit;
  uint32_t since = 0;
};
