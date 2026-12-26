"""Score the soccer planner over random starts, on CPU.

    uv run python -m mjlab_microduck.wonderduck.soccer.evaluate --attempts 100
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
import os
from pathlib import Path

from .arena import ArenaCfg, SoccerSimulation, WALKING_POLICY, play

_sim = None


def _start(walking, profile, soccer=None):
    global _sim
    _sim = SoccerSimulation(walking, profile, soccer)


def _attempt(job):
    seed, cfg = job
    return play(_sim, seed, cfg)


def wilson(successes, total, z=1.96):
    """95% interval for a success rate."""
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - spread, centre + spread


def summarize(results):
    outcomes = Counter(result["outcome"] for result in results)
    times = sorted(result["seconds"] for result in results if result["outcome"] == "goal")
    return dict(attempts=len(results), goal_rate=outcomes["goal"] / len(results),
                goal_rate_95=[round(v, 3) for v in wilson(outcomes["goal"], len(results))],
                outcomes=dict(outcomes),
                median_seconds_to_goal=times[len(times) // 2] if times else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walking", type=Path, default=WALKING_POLICY)
    parser.add_argument("--soccer", type=Path, help="Learned soccer policy, exported to ONNX")
    parser.add_argument("--collision-profile", help="Default: the profile the policy was trained with")
    parser.add_argument("--attempts", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--perfect-vision", action="store_true",
                        help="Give the planner exact ball and robot positions")
    parser.add_argument("--find-goal", action="store_true",
                        help="Find the goal by its posts instead of being told where it is")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--json", type=Path, help="Write the summary and every attempt here")
    args = parser.parse_args()
    cfg = replace(ArenaCfg(), seconds=args.seconds, perfect_vision=args.perfect_vision,
                  find_goal=args.find_goal)
    jobs = [(args.first_seed + i, cfg) for i in range(args.attempts)]
    with ProcessPoolExecutor(args.workers, initializer=_start,
                             initargs=(args.walking, args.collision_profile, args.soccer)) as pool:
        results = list(pool.map(_attempt, jobs))
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.write_text(json.dumps(dict(summary=summary, attempts=results), indent=1) + "\n")


if __name__ == "__main__":
    main()
