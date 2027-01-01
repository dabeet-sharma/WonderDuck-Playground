#!/usr/bin/env bash
# Train the skateboard policy on the GPU, then test its checkpoints on the CPU.
# Run from the repository folder:
#
#     bash experiments/skateboard/train_and_test.sh OUTPUT_FOLDER
#
# To queue it behind another training, set WAIT_FOR to a file which that training makes
# when it is finished, and WAIT_SCRIPT to the name of its script: if that script was
# running and has been gone for an hour, this one starts anyway, unless a training runs.
# Other settings: ROUNDS, NUM_ENVS, WORKERS, SCREEN and FINAL (rides for each test),
# START (a checkpoint to go on from) and TRAIN_ARGS, such as "--gpu-ids None".
# If the ducks still reach less than MIN_SHARE of the speed asked for after CHECK_AT rounds,
# they are not learning to push off, and the training ends early to free the GPU.
# OUTPUT_FOLDER/TRAINED appears when the GPU is free again, and DONE_FILE at the
# end, also after a failure or a stop, so that the next job can start: it holds the exit code.
set -u
OUT="${1:?give an output folder}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
RUNS="logs/rsl_rl/wonderduck_skateboard"
left="${ROUNDS:-5000}"; envs="${NUM_ENVS:-4096}"; workers="${WORKERS:-4}"
rm -f "$OUT/TRAINED" "$OUT/run.exit" "$OUT/STOPPED_EARLY"
finish() {
  code=$?
  echo $code >"$OUT/run.exit"
  [ -n "${DONE_FILE:-}" ] && echo "exit code $code" >"$DONE_FILE"
  echo "$(date) ended, code $code"
}
say() { echo "$(date) $*"; }
newest_run() { ls -td "$RUNS"/*_skateboard 2>/dev/null | head -1; }
numbers() { ls "$1" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n; }
# Ends a training that learned nothing: process, log, rounds done before.
watch_progress() {
  while kill -0 "$1" 2>/dev/null; do
    sleep "${CHECK_EVERY:-60}"
    python3 - "$2" "$3" "${CHECK_AT:-2000}" "${MIN_SHARE:-0.1}" <<'P' || { touch "$OUT/STOPPED_EARLY"; pkill -TERM -P "$1"; kill "$1"; return; }
import re, sys
log = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
rounds = re.findall(r"Learning iteration (\d+)/", log)
shares = [float(x) for x in re.findall(r"twist/speed_share:\s*(-?[\d.]+)", log)][-100:]
late = rounds and int(sys.argv[2]) + int(rounds[-1]) - int(rounds[0]) >= int(sys.argv[3])
sys.exit(bool(late and shares and sum(shares) / len(shares) < float(sys.argv[4])))
P
  done
}
training() { pgrep -f "bin/train Mjlab-" >/dev/null; }

if [ -n "${WAIT_FOR:-}" ]; then
  say "waiting for $WAIT_FOR"
  seen=0; gone=0
  while [ ! -e "$WAIT_FOR" ]; do
    if pgrep -f "${WAIT_SCRIPT:-nothing-to-look-for}" >/dev/null; then seen=1; gone=0
    elif [ $seen = 1 ]; then gone=$((gone + 1)); fi
    [ $gone -ge 60 ] && ! training && { say "$WAIT_SCRIPT has been gone for an hour"; break; }
    sleep 60
  done
  while training; do sleep 60; done
fi
# From here on others may wait for this one. An interrupted wait must not wake them.
trap finish EXIT

# A crash goes on from the last checkpoint, with fewer robots if memory ran out.
first=(); [ -n "${START:-}" ] && first=(--init-checkpoint "$START")
resume=(); dirs=(); at=0
for try in 1 2 3 4; do
  say "try $try: $envs robots, $left rounds ${resume[*]:-}"
  before=$(newest_run)
  uv run --frozen train Mjlab-Skateboard-Flat-Wonderduck --env.scene.num-envs "$envs" \
    --agent.max-iterations "$left" ${first[@]+"${first[@]}"} ${resume[@]+"${resume[@]}"} ${TRAIN_ARGS:-} \
    >"$OUT/train_$try.log" 2>&1 &
  child=$!
  watch_progress $child "$OUT/train_$try.log" "$at" &
  watcher=$!
  wait $child; code=$?
  kill $watcher 2>/dev/null; wait $watcher 2>/dev/null
  dir=$(newest_run)
  if [ -n "$dir" ] && [ "$dir" != "$before" ]; then
    last=$(numbers "$dir" | tail -1)
    # The first rounds only teach the critic: such a checkpoint is no progress.
    if [ -n "$last" ] && [ "$last" -gt "$at" ]; then
      dirs+=("$dir"); left=$((left - last + at)); at=$last; first=()
      resume=(--agent.resume True --agent.load-run "$(basename "$dir")" --agent.load-checkpoint "model_$last.pt")
    fi
  fi
  [ $code -eq 0 ] && break
  [ -e "$OUT/STOPPED_EARLY" ] && { say "stopped early: the ducks hardly get going"; break; }
  say "training stopped with code $code"
  grep -qi "out of memory\|failed to allocate" "$OUT/train_$try.log" && envs=2048
  [ "$left" -lt 250 ] && break
  sleep 60
done
touch "$OUT/TRAINED"
[ ${#dirs[@]} -gt 0 ] || { say "no checkpoints were made"; exit 1; }

try_out() { # output, seed, sessions for each test, policies
  local out="$1" seed="$2" sessions="$3"; shift 3
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --frozen python -m mjlab_microduck.wonderduck.skateboard.sessions \
    "$@" --seed "$seed" --sessions "$sessions" --workers "$workers" --out "$out" >>"$OUT/test.log" 2>&1 \
    || say "testing failed, see test.log"
}
policies=()
for dir in "${dirs[@]}"; do for n in $(numbers "$dir"); do
  [ "$n" -ge "${FROM:-1000}" ] && [ -e "$dir/model_$n.onnx" ] && policies+=("$dir/model_$n.onnx")
done; done
[ ${#policies[@]} -gt 0 ] || { say "nothing to test"; exit 1; }
# Test the best three again with new robots, or luck would pick.
try_out "$OUT/screen.json" 610000 "${SCREEN:-60}" "${policies[@]}"
top=$(python3 - "$OUT/screen.json" "${policies[@]}" <<'P'
import json, os, sys
scores = json.load(open(sys.argv[1]))["policies"]
paths = [path for path in sys.argv[2:] if os.path.basename(path) in scores]
print("\n".join(sorted(paths, key=lambda path: -scores[os.path.basename(path)]["score"])[:3]))
P
)
[ -n "$top" ] || { say "nothing was scored"; exit 1; }
mapfile -t top <<<"$top"
try_out "$OUT/semifinal.json" 620000 "${FINAL:-200}" "${top[@]}"
best=$(python3 - "$OUT/semifinal.json" "${top[@]}" <<'P'
import json, os, sys
best = json.load(open(sys.argv[1]))["best"]
print(next(path for path in sys.argv[2:] if os.path.basename(path) == best))
P
)
[ -n "$best" ] || { say "nothing was picked"; exit 1; }
say "picked $best"
echo "$best" >"$OUT/picked.txt"; cp "$best" "$OUT/policy.onnx"
# Seeds that nothing was chosen on.
try_out "$OUT/final.json" 630000 "${FINAL:-200}" "$OUT/policy.onnx"
say "final: $(tr -d '\n ' <"$OUT/final.json" 2>/dev/null | head -c 1500)"
