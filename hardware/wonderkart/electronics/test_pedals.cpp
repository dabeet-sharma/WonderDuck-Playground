// g++ -std=c++17 -Wall -Wextra -Werror test_pedals.cpp -o /tmp/test_pedals && /tmp/test_pedals
#include <cassert>
#include <cstdio>
#include "wonderkart_drive/pedals.h"

// A magnet this many mm from the sensor, moving the output down from 1.65 V.
static float hall(float mm) { return 1.65f - 0.75f * powf(5.0f / mm, 3); }

struct Kart {
  Pedal pedal;
  uint32_t now = 1000;
  void run(float volts, uint32_t ms, bool allowed = true) { for (uint32_t t = 0; t < ms; t += 5) pedal.update(now += 5, 0.005f, volts, allowed); }
};

static Kart learned() {
  Kart k;
  Learner l;
  l.start(0);
  bool done = false;
  for (uint32_t t = 0; t <= Learner::TOTAL_MS && !done; t += 5) done = l.update(t, hall(t > 3000 && t < 5000 ? 5.0f : 9.0f), k.pedal.range);
  assert(done && k.pedal.learned());
  return k;
}

int main() {
  Kart k = learned();
  assert(fabsf(k.pedal.travel(hall(9)) - 0) < 0.02f && fabsf(k.pedal.travel(hall(7)) - 0.5f) < 0.03f && fabsf(k.pedal.travel(hall(5)) - 1) < 0.03f);

  k.run(hall(9), 200);  assert(k.pedal.duty == 0);                 // foot off: brake
  k.run(hall(5), 100);  assert(k.pedal.duty > 0.2f && k.pedal.duty < 0.5f);   // builds up
  k.run(hall(5), 400);  assert(k.pedal.duty == 1);
  k.run(hall(7), 200);  assert(fabsf(k.pedal.duty - 0.46f) < 0.05f);
  k.run(hall(9), 150);  assert(k.pedal.duty == 0);

  k.run(hall(5), 6000); assert(k.pedal.duty == 0 && k.pedal.jammed);         // jammed
  k.run(hall(9), 100); assert(!k.pedal.jammed); k.run(hall(5), 500); assert(k.pedal.duty == 1);        // works again once released
  k.run(0.0f, 200);     assert(k.pedal.duty == 0 && !k.pedal.ok);  // wire off
  k.run(3.3f, 200);     assert(k.pedal.duty == 0 && !k.pedal.ok);
  k.run(2.6f, 200);     assert(k.pedal.duty == 0 && !k.pedal.ok);  // the board can't read above this
  k.run(hall(5), 200, false); assert(k.pedal.duty == 0);           // the other pedal's fault stops this one too

  Kart down = learned();
  down.run(hall(5), 1000); assert(down.pedal.duty == 0);           // already pressed at switch-on
  Kart fresh;
  fresh.run(hall(9), 100); fresh.run(hall(5), 1000); assert(fresh.pedal.duty == 0);   // never learned

  Learner idle;                                                    // nobody pressed it: keep the old values
  PedalRange before = k.pedal.range, after = before;
  idle.start(0);
  for (uint32_t t = 0; t <= Learner::TOTAL_MS; t += 5) idle.update(t, hall(9), after);
  assert(after.rest == before.rest && after.pressed == before.pressed);

  BatteryGuard b(4.0f);
  uint32_t t = 0;
  for (; t < 5000; t += 5) b.update(t, 4.9f);
  for (; t < 7000; t += 5) b.update(t, 3.7f);
  assert(!b.empty);
  for (; t < 9000; t += 5) b.update(t, 3.7f);
  assert(b.empty);
  puts("all pedal tests passed");
}
