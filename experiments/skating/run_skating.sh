#!/usr/bin/env bash
# Waits for the headstand job, trains roller skating, then tests the checkpoints.
set -u
export PATH="$HOME/.local/bin:$PATH"
MAIN="${MAIN:-$HOME/wonderduck-playground}"; TREE="${TREE:-$HOME/wonderduck-skating}"
OUT="${OUT:-$HOME/skating-logs}"
RUNS="$TREE/logs/rsl_rl/wonderduck_skating"
ROUNDS="${ROUNDS:-4000}"; ROBOTS="${ROBOTS:-4096}"; POLL="${POLL:-60}"; EVERY="${EVERY:-500}"
TASK=Mjlab-Skating-Flat-Wonderduck
mkdir -p "$OUT"; cd "$TREE" || exit 1
exec >>"$OUT/run.log" 2>&1
exec 9>"$OUT/lock"; flock -n 9 || { echo "already running"; exit 1; }
rm -f "$OUT/run.exit" "$MAIN/SKATING_DONE"
echo $$ >"$OUT/run_skating.pid"
say() { echo "$(date) $*"; }
child=""
finish() {
  code=$?
  trap - EXIT TERM INT
  [ -n "$child" ] && kill -- "-$child" 2>/dev/null && sleep 10 && kill -9 -- "-$child" 2>/dev/null
  echo $code >"$OUT/run.exit"
  say "ended, code $code"
  touch "$MAIN/SKATING_DONE"   # The next job in the queue waits for this, whatever happened here.
  exit $code
}
trap finish EXIT; trap 'exit 143' TERM INT
# In its own process group, so that finish() stops all of it.
run() { # log command...
  local log="$1"; shift
  setsid "$@" >"$log" 2>&1 9>&- &
  child=$!; wait $child; local code=$?; child=""; return $code
}

say "waiting for the headstand"
gone=0
until [ -f "$MAIN/HEADSTAND_DONE" ]; do
  if pgrep -f run_headstand.sh >/dev/null; then gone=0; else gone=$((gone + 1)); fi
  [ "$gone" -ge 60 ] && { say "headstand script gone for 60 checks, going on"; break; }
  sleep "$POLL"
done
for _ in $(seq 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  [ "${used:-0}" -lt 5000 ] && break
  sleep "$POLL"
done
say "GPU memory in use: ${used:-?} MB"

run "$OUT/sync.log" uv sync --frozen || { say "setup failed"; exit 1; }
START="$OUT/start.pt"
run "$OUT/start.log" uv run --frozen python scripts/prepare_skating_start.py experiments/skating/start.npz "$START" \
  || { say "making the start checkpoint failed"; exit 1; }

newest_run() { ls -td "$RUNS"/*_"$1" 2>/dev/null | head -1; }
last_of() { ls "$1" 2>/dev/null | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1; }
train() { # log name warm start-checkpoint rounds
  run "$1" env MICRODUCK_WARM_START="$3" uv run --frozen train $TASK --init-checkpoint "$4" \
    --env.scene.num-envs "$ROBOTS" --agent.run-name "$2" --agent.max-iterations "$5" ${EXTRA:-}
}

for _ in 1 2; do
  say "trial run with $ROBOTS robots"
  if train "$OUT/trial.log" trial 1 "$START" 5; then trial=ok; break; fi
  trial=failed; say "trial run failed"
  grep -qi "out of memory\|failed to allocate" "$OUT/trial.log" && ROBOTS=$((ROBOTS / 2))
  sleep "$POLL"
done
[ "$trial" = ok ] || exit 1

from="$START"; warm=1; left=$ROUNDS; dirs=(); ok=0
for try in 1 2 3 4; do
  say "try $try: $ROBOTS robots, $left rounds, from $from"
  before=$(newest_run skating)
  train "$OUT/train_$try.log" skating $warm "$from" "$left"; code=$?
  dir=$(newest_run skating)
  if [ -n "$dir" ] && [ "$dir" != "$before" ]; then
    last=$(last_of "$dir")
    if [ -n "$last" ]; then
      dirs+=("$dir")
      # Round numbers go on after a crash, so the last one says how much is left.
      if [ "$last" -gt 0 ]; then from="$dir/model_$last.pt"; warm=0; left=$((ROUNDS - last - 1)); fi
    fi
  fi
  [ $code -eq 0 ] && { ok=1; break; }
  say "training stopped with code $code"
  grep -qi "out of memory\|failed to allocate" "$OUT/train_$try.log" && ROBOTS=$((ROBOTS / 2))
  [ "$left" -lt $((ROUNDS / 40 + 1)) ] && { ok=1; break; }
  sleep "$POLL"
done
[ ${#dirs[@]} -gt 0 ] || { say "no checkpoints were made"; exit 1; }

picks=("$START")
for dir in "${dirs[@]}"; do
  last=$(last_of "$dir")
  for n in $(ls "$dir" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n); do
    if [ "$n" -gt 0 ] && { [ $((n % EVERY)) -eq 0 ] || [ "$n" = "$last" ]; }; then picks+=("$dir/model_$n.pt"); fi
  done
done
say "testing ${#picks[@]} checkpoints"
run "$OUT/eval.log" uv run --frozen python scripts/eval_skating.py "${picks[@]}" --out "$OUT/eval.json" \
  --num-envs "${TEST_ROBOTS:-1024}" --seconds "${TEST_SECONDS:-30}" || say "testing failed"
[ $ok -eq 1 ]
