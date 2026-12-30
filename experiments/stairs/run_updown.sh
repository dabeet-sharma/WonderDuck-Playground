#!/usr/bin/env bash
# Waits for the graphics card, trains walking down the stairs, then tests it.
#
#   WAIT_FILES="path1 path2" WAIT_SCRIPT=name experiments/stairs/run_updown.sh
#
# Starts when one of WAIT_FILES exists, or when no process named WAIT_SCRIPT has
# been seen for an hour, and no other training is on the card. Leaves two files:
# $OUT/TRAINED when the card is free again, $DONE when the tests are over too.
# Both appear after a failure as well, but not after a hard kill or a restart.
set -u
export PATH="$HOME/.local/bin:$PATH"
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${OUT:-$HOME/stairs-down-logs}"; DONE="${DONE:-$HOME/wonderduck-playground/STAIRS_DOWN_DONE}"
TASK=Mjlab-StairsUpDown-Wonderduck
RUNS="$TREE/logs/rsl_rl/wonderduck_stairs"
ROUNDS="${ROUNDS:-4000}"; POLL="${POLL:-60}"; WORKERS="${WORKERS:-2}"
WAIT_FILES="${WAIT_FILES:-}"; WAIT_SCRIPT="${WAIT_SCRIPT:-}"
mkdir -p "$OUT/eval"; cd "$TREE" || exit 1
exec >>"$OUT/run.log" 2>&1
exec 9>"$OUT/lock"; flock -n 9 || { echo "already running"; exit 1; }
rm -f "$OUT/run.exit" "$OUT/TRAINED" "$OUT/BAD"
trap 'code=$?; touch "$OUT/TRAINED" "$DONE"; echo $code >"$OUT/run.exit"; echo "$(date) ended, code $code"' EXIT
say() { echo "$(date) $*"; }
other_training() { pgrep -f "bin/train Mjlab-" >/dev/null; }

say "waiting for the job ahead"
gone=0
while [ -n "$WAIT_FILES" ]; do
  for file in $WAIT_FILES; do [ -e "$file" ] && break 2; done
  if [ -n "$WAIT_SCRIPT" ] && pgrep -f "$WAIT_SCRIPT" >/dev/null; then gone=0; else gone=$((gone + 1)); fi
  [ "$gone" -ge 60 ] && { say "the job ahead is gone without its finish file, going on"; break; }
  sleep "$POLL"
done
# The card has to be empty, and the computer needs room for the simulator.
for _ in $(seq 120); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  free_mb=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  other_training || { [ "${used:-0}" -lt 4000 ] && [ "${free_mb:-0}" -gt 7000 ] && break; }
  sleep "$POLL"
done
say "GPU memory in use: ${used:-?} MB, free RAM: ${free_mb:-?} MB"
other_training && { say "another training is still on the card, giving up"; exit 1; }

uv sync --frozen || exit 1
newest_run() { ls -td "$RUNS"/*_stairs_updown 2>/dev/null | head -1; }
numbers() { ls "$1" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n; }

# Stops a run that is going nowhere, so the card is not held for hours.
watch_run() { # log, pid of the training
  while kill -0 "$2" 2>/dev/null; do
    sleep 300
    verdict=$(python3 experiments/stairs/run_health.py "$1" 2>>"$OUT/health.log")
    echo "$(date) $verdict" >>"$OUT/health.log"
    case "$verdict" in bad*) say "stopping the run: $verdict"; echo "$verdict" >"$OUT/BAD"
      pkill -f "bin/train $TASK"; return;; esac
  done
}

left=$ROUNDS; envs=4096; resume=(); ok=0
for try in 1 2 3 4; do
  say "try $try: $envs robots, $left rounds ${resume[*]:-from the climbing policy}"
  uv run --frozen train $TASK --env.scene.num-envs "$envs" --env.sim.nconmax 48 --env.sim.njmax 300 \
    --agent.max-iterations "$left" "${resume[@]}" >"$OUT/train_$try.log" 2>&1 &
  pid=$!
  watch_run "$OUT/train_$try.log" $pid &
  watcher=$!
  wait $pid; code=$?
  kill $watcher 2>/dev/null
  [ -f "$OUT/BAD" ] && break
  [ $code -eq 0 ] && { ok=1; break; }
  say "training stopped with code $code"
  grep -qi "out of memory\|failed to allocate" "$OUT/train_$try.log" && envs=2048
  dir=$(newest_run); last=$([ -n "$dir" ] && numbers "$dir" | tail -1)
  if [ -n "$last" ] && [ "$last" -gt 0 ] && [ "$dir" -nt "$OUT/lock" ]; then
    # Checkpoint numbers keep counting across a resumed run.
    left=$((ROUNDS - last))
    resume=(--agent.resume True --agent.load-run "$(basename "$dir")" --agent.load-checkpoint "model_$last.pt")
  fi
  [ "$left" -lt 250 ] && { ok=1; break; }
  sleep "$POLL"
done
touch "$OUT/TRAINED"
say "training over, the card is free"
[ -f "$OUT/BAD" ] && exit 2

# Tests on the processor only: every 500th checkpoint from 1,500 on, and the last.
export CUDA_VISIBLE_DEVICES=""
test_one() { # policy, output name, extra options
  uv run --frozen python experiments/stairs/evaluate.py "$1" --workers "$WORKERS" --json "$OUT/eval/$2.json" "${@:3}" \
    >>"$OUT/eval.log" 2>&1 || say "test failed: $2"
}
: >"$OUT/eval/list.txt"
part=0
for dir in $(ls -d "$RUNS"/*_stairs_updown 2>/dev/null); do
  [ "$dir" -nt "$OUT/lock" ] || continue
  part=$((part + 1)); last=$(numbers "$dir" | tail -1)
  for n in $(numbers "$dir"); do
    { [ "$n" -ge 1500 ] && [ $((n % 500)) -eq 0 ]; } || [ "$n" = "$last" ] || continue
    name="run${part}_$n"
    uv run --frozen python scripts/export.py $TASK --checkpoint-file "$dir/model_$n.pt" \
      --onnx-file "$OUT/eval/$name.onnx" >>"$OUT/eval.log" 2>&1 || { say "export failed: $name"; continue; }
    echo "$name" >>"$OUT/eval/list.txt"
    for tread in 120 90; do
      test_one "$OUT/eval/$name.onnx" "pick_${name}_up_$tread" --heights 20 30 40 --tread $tread --stand 2
      test_one "$OUT/eval/$name.onnx" "pick_${name}_down_$tread" --heights 10 20 30 40 --tread $tread --down --stand 2
    done
  done
done
best=$(python3 experiments/stairs/run_health.py --pick "$OUT/eval")
say "picked: $best"
[ -n "$best" ] || exit 1
echo "$best" >"$OUT/picked.txt"
# Seeds 20 to 59 were not used to pick.
for tread in 120 90; do
  test_one "$OUT/eval/$best.onnx" "final_up_$tread" --heights 0 20 30 40 --tread $tread --stand 2 --first-seed 20 --trials 40
  test_one "$OUT/eval/$best.onnx" "final_down_$tread" --heights 0 10 20 30 40 --tread $tread --down --stand 2 --first-seed 20 --trials 40
done
[ $ok -eq 1 ]
