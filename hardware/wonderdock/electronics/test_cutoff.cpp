// g++ -std=c++17 -Wall test_cutoff.cpp -o test_cutoff && ./test_cutoff
#include "wonderdock_cutoff/cutoff.h"
#include <cstdio>
#include <functional>
#include <cstdlib>
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
constexpr uint32_t MIN = 60000;
struct Rig { Cutoff c; uint32_t t; uint32_t on = 0;
  explicit Rig(uint32_t t0 = 0) : t(t0) {}
  void run(uint32_t ms, std::function<float(uint32_t)> amps, bool ok = true, float volts = 8.f) {   // amps drawn while the relay is closed
    for (uint32_t e = 0; e < ms; e += 50) { c.update(t, c.relay ? amps(e) : 0.f, volts, ok); on += c.relay ? 50 : 0; t += 50; } } };
int main() {
  auto none = [](uint32_t) { return 0.f; };
  auto full = [](uint32_t) { return 2.f; };
  { Rig r; r.run(10 * MIN, none); CHECK(r.c.state == DockState::Probe); CHECK(r.on < 10 * MIN / 5); }       // empty dock: mostly dead
  { Rig r; r.run(5000, full); CHECK(r.c.state == DockState::Charging && r.c.relay); }                       // starts within 5 s
  { Rig r; r.run(70 * MIN, [](uint32_t e) { return e < 60 * MIN ? 2.f : 0.1f; });                           // tapers: done
    CHECK(r.c.state == DockState::Done); r.run(30 * MIN, [](uint32_t) { return 0.1f; }); CHECK(r.c.state == DockState::Done);
    r.run(MIN, none); CHECK(r.c.state == DockState::Probe); r.run(5000, full); CHECK(r.c.state == DockState::Charging); }
  { Rig r; r.run(121 * MIN, [](uint32_t) { return 0.7f; }); CHECK(r.c.state == DockState::Done); }          // idle draw hides the taper
  { Rig r; r.run(5000, full); r.run(3000, none); CHECK(r.c.state == DockState::Probe); }                    // duck walks off
  { Rig r; r.run(5000, full); r.run(1000, [](uint32_t) { return 3.f; }); CHECK(r.c.state == DockState::Fault && !r.c.relay);
    r.run(10 * MIN, full); CHECK(r.c.state == DockState::Fault && !r.c.relay); }                            // too much current latches off
  { Rig r; r.run(5000, full); r.run(100, full, false); CHECK(r.c.state == DockState::Fault && !r.c.relay); } // sensor lost
  { Rig r; r.run(5000, full, true, 0.3f); CHECK(r.c.state == DockState::Fault && r.on < 1000); }             // metal across the contacts
  { Rig r(0xFFFFFFFFu - 30 * MIN); r.run(5000, full); r.run(121 * MIN, full); CHECK(r.c.state == DockState::Done); } // clock wraps
  puts("all cutoff tests passed");
}
