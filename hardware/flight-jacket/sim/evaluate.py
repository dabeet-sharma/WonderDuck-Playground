"""Score whole trips with the flight jacket over random starts, on CPU.

    uv run --with opencv-python-headless python hardware/flight-jacket/sim/evaluate.py sitstand.onnx --trips 100

Each trip starts 0.4 to 1 m from the rig, up to 45 degrees off its axis and facing anywhere. A whole trip is: seated,
locked, flown to 0.8 m, 1.5 m ahead, through a 3 m/s side gust, landed upright, unlocked, and standing clear of the rig.
--fan-failure stops one fan in mid-air in a few flights, with and without a safety line, and reports what happens.
Each simulated duck needs about 3 GB of memory, so keep --workers low.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2                                        # noqa: E402
import numpy as np                                # noqa: E402

from flight import safety_line                    # noqa: E402
from rig_physics import Duck                      # noqa: E402
from trip import trip                             # noqa: E402

_duck = None
FAN_NAMES = ("left wing fan", "right wing fan", "tail fan")


def _start(sit_policy):
    global _duck
    cv2.setNumThreads(1)
    _duck = Duck(sit_policy)


def run(job):
    seed, failed_fan, line = job
    result = trip(_duck, seed, failed_fan=failed_fan, tether=safety_line() if line else None)
    if failed_fan is not None:
        result.update(failed_fan=FAN_NAMES[failed_fan], safety_line=line)
    return result


def summarise(results):
    whole = [r for r in results if r["outcome"] == "whole trip"]
    flown = [r["flight"] for r in results if "flight" in r]
    summary = dict(trips=len(results), whole_trips=len(whole), outcomes=dict(Counter(r["outcome"] for r in results)),
                   stopped_at=dict(Counter(r["stage"] for r in results if r["outcome"] != "whole trip")),
                   seated_on_attempt=dict(sorted(Counter(r["attempts"] for r in results if "attempts" in r).items())),
                   duck_fell=sum(not r["duck_upright"] for r in results),
                   rig_tipped=sum(not r["rig_upright"] for r in results))
    if flown:
        summary.update(
            flights=len(flown),
            worst_tilt_deg=max(f["tilt_deg"] for f in flown),
            highest_throttle=max(f["throttle"] for f in flown),
            hover_watts=round(float(np.mean([f["hover_watts"] for f in flown]))),
            minutes_per_battery=round(float(np.mean([f["minutes_per_battery"] for f in flown])), 1),
            hardest_touchdown_m_s=max(f["touchdown_speed"] or 0. for f in flown),
            worst_loop_slip_mm=max(r["loop_slip_mm"] for r in results if "flight" in r),
            median_trip_seconds=float(np.median([r["seconds"] for r in whole])) if whole else None)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sit_policy", type=Path, help="Hiwonder's sitstand.onnx")
    parser.add_argument("--trips", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fan-failure", action="store_true", help="stop one fan in mid-air instead")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    seeds = range(args.first_seed, args.first_seed + args.trips)
    if args.fan_failure:
        jobs = [(seed, fan, line) for seed in seeds for fan in (0, 2) for line in (False, True)]
    else:
        jobs = [(seed, None, False) for seed in seeds]
    results = []
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(args.sit_policy,)) as pool:
        for result in pool.map(run, jobs):
            results.append(result)
            print(json.dumps(result), flush=True)
    if args.fan_failure:
        summary = {}
        for fan in (0, 2):
            for line in (False, True):
                rows = [r for r in results if r.get("failed_fan") == FAN_NAMES[fan] and r["safety_line"] is line
                        and "flight" in r]
                summary[f"{FAN_NAMES[fan]}, {'with' if line else 'no'} safety line"] = dict(
                    flights=len(rows), rig_ended_upright=sum(r["rig_upright"] for r in rows),
                    lowest_point_m=[round(r["flight"]["lowest_after_failure"], 2) for r in rows],
                    still_locked=sum(r["locked_after_flight"] for r in rows))
    else:
        summary = summarise(results)
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(dict(summary=summary, trips=results), indent=1) + "\n")


if __name__ == "__main__":
    main()
