#!/usr/bin/env bash
# Waits for the graphics card, then trains the second steering try.
#
#   WAIT_FILES="path1 path2" WAIT_SCRIPT=name experiments/basketball/run_steer_tight.sh PATH/model_2500.pt
#
# Starts when one of WAIT_FILES exists, or when no process named WAIT_SCRIPT has
# been seen for an hour, and no other training is on the card. Stops early when
# the robots no longer stay on the ball. Leaves $DONE when the card is free again,
# after a failure as well, but not after a hard kill or a restart.
set -u
export PATH="$HOME/.local/bin:$PATH"
start="${1:?give the steering checkpoint to start from, for example model_2500.pt}"
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${OUT:-$HOME/steer-tight-logs}"; DONE="${DONE:-$HOME/wonderduck-playground/STEER_TIGHT_DONE}"
TASK=Mjlab-Basketball-SteerTight-Flat-Wonderduck
ROUNDS="${ROUNDS:-4000}"; POLL="${POLL:-60}"
WAIT_FILES="${WAIT_FILES:-}"; WAIT_SCRIPT="${WAIT_SCRIPT:-}"
mkdir -p "$OUT"; cd "$TREE" || exit 1
exec >>"$OUT/run.log" 2>&1
exec 9>"$OUT/lock"; flock -n 9 || { echo "already running"; exit 1; }
rm -f "$OUT/run.exit" "$OUT/BAD"
trap 'code=$?; touch "$DONE"; echo $code >"$OUT/run.exit"; echo "$(date) ended, code $code"' EXIT
say() { echo "$(date) $*"; }
other_training() { pgrep -f "bin/train Mjlab-" >/dev/null; }
[ -f "$start" ] || { say "no such file: $start"; exit 1; }

say "waiting for the job ahead"
gone=0
while [ -n "$WAIT_FILES" ]; do
  for file in $WAIT_FILES; do [ -e "$file" ] && break 2; done
  if [ -n "$WAIT_SCRIPT" ] && pgrep -f "$WAIT_SCRIPT" >/dev/null; then gone=0; else gone=$((gone + 1)); fi
  [ "$gone" -ge 60 ] && { say "the job ahead is gone without its finish file, going on"; break; }
  sleep "$POLL"
done
# The card has to be empty, and the computer needs room for the simulator.
for _ in $(seq 240); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  free_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  other_training || { [ "${used:-0}" -lt 4000 ] && [ "${free_mb:-0}" -gt 7000 ] && break; }
  sleep "$POLL"
done
say "GPU memory in use: ${used:-?} MB, free RAM: ${free_mb:-?} MB"
other_training && { say "another training is still on the card, giving up"; exit 1; }

uv sync --frozen || exit 1
# Mean episode length in steps; a full try is 1,000. The run starts near 900.
verdict() {
  python3 - "$1" <<'PY'
import math, re, sys
text = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
rounds = re.findall(r"Learning iteration (\d+)/", text)
length = [float(v) for v in re.findall(r"Mean episode length:\s*([-+\w.]+)", text)]
reward = [float(v) for v in re.findall(r"Mean reward:\s*([-+\w.]+)", text)]
seen = len(rounds)
if seen >= 50 and reward and not all(math.isfinite(v) for v in reward[-20:]):
    print("bad: the reward is not a number"); sys.exit()
recent = length[-50:]
if seen >= 400 and recent and sum(recent) / len(recent) < 450:
    print(f"bad: robots fall off, mean try {sum(recent) / len(recent):.0f} of 1000 steps after {seen} rounds"); sys.exit()
print(f"ok: {seen} rounds, mean try {sum(recent) / len(recent) if recent else 0:.0f} steps")
PY
}
say "training $ROUNDS rounds from $start"
MICRODUCK_WARM_START=1 uv run --frozen train $TASK --init-checkpoint "$start" --env.scene.num-envs 4096 \
  --env.sim.nconmax 48 --env.sim.njmax 300 --agent.max-iterations "$ROUNDS" >"$OUT/train.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  sleep 300
  result=$(verdict "$OUT/train.log" 2>>"$OUT/health.log"); echo "$(date) $result" >>"$OUT/health.log"
  case "$result" in bad*) say "stopping the run: $result"; echo "$result" >"$OUT/BAD"; pkill -f "bin/train $TASK";; esac
done
wait $pid; code=$?
say "training over with code $code, the card is free"
[ -f "$OUT/BAD" ] && exit 2
exit $code
