"""Read a stair training log, or pick the best tested checkpoint.

    python3 run_health.py TRAIN.log              prints "ok ..." or "bad ..."
    python3 run_health.py TRAIN.log --iteration  prints the last iteration number
    python3 run_health.py --pick EVAL_FOLDER     prints the name of the best policy

Uses only the standard library, so the queue script can call it anywhere.
"""

import json
import math
from pathlib import Path
import re
import sys

NUMBER = r"([-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf))"


def read(log):
    """Latest iteration and the latest value of every logged number."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", Path(log).read_text(errors="replace"))
    iterations = re.findall(r"Learning iteration (\d+)/(\d+)", text)
    values = {}
    for name, value in re.findall(r"^\s*([\w/ ]+?):\s*" + NUMBER + r"\s*$", text, flags=re.M | re.I):
        values.setdefault(name.strip(), []).append(float(value))
    return (int(iterations[-1][0]) if iterations else 0), len(iterations), values


def health(log):
    """A run is bad when it cannot recover, not when it is merely slow."""
    iteration, seen, values = read(log)
    last = lambda name, default=0.: values.get(name, [default])[-1]
    recent = lambda name, count: values.get(name, [])[-count:]
    reward = recent("Mean reward", 20)
    if iteration >= 50 and reward and not all(math.isfinite(value) for value in reward):
        return f"bad: the reward is not a number at iteration {iteration}"
    resets = recent("Episode_Termination/nan_state", 50)
    if len(resets) == 50 and sum(value > 0 for value in resets) >= 25:
        return f"bad: the simulation broke in {sum(value > 0 for value in resets)} of the last 50 iterations"
    up, down = last("Curriculum/stair_levels/up/success", 1.), last("Curriculum/stair_levels/down/success", 1.)
    down_mm = last("Curriculum/stair_levels/down/mean_step_mm", 99.)
    # A resumed run starts on low steps again, so judge only what this log has seen.
    if seen >= 1200 and up < .5:
        return f"bad: climbing was lost, success {up:.2f} at iteration {iteration}"
    if seen >= 1500 and down_mm < 8.:
        return f"bad: no progress going down, {down_mm:.1f} mm steps at iteration {iteration}"
    return f"ok: iteration {iteration}, up {up:.2f}, down {down:.2f} on {down_mm:.1f} mm steps"


def pick(folder):
    """Most descents, among the policies that still climb about as well as the best."""
    folder = Path(folder)
    scores = {}
    for name in (folder / "list.txt").read_text().split():
        count = {"up": 0, "down": 0}
        for direction in count:
            for file in folder.glob(f"pick_{name}_{direction}_*.json"):
                for result in json.loads(file.read_text())["results"]:
                    if result["step_height_mm"] >= 20:
                        count[direction] += sum(trial["outcome"] == "success" for trial in result["trials"])
        scores[name] = count
        print(name, count, file=sys.stderr)
    if not scores:
        return ""
    best_up = max(count["up"] for count in scores.values())
    able = {name: count for name, count in scores.items() if count["up"] >= best_up - 4}
    # Later checkpoints win ties: list.txt is in training order.
    return max(reversed(list(able)), key=lambda name: (able[name]["down"], able[name]["up"]))


if __name__ == "__main__":
    if sys.argv[1] == "--pick":
        print(pick(sys.argv[2]))
    elif sys.argv[-1] == "--iteration":
        print(read(sys.argv[1])[0])
    else:
        print(health(sys.argv[1]))
