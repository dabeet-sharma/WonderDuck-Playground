#!/usr/bin/env bash
# Train the learned soccer player on the GPU, then score its checkpoints on the
# CPU against the planner. Run from the repository folder:
#
#     bash experiments/soccer/train_and_score.sh OUTPUT_FOLDER
#
# Settings: ROUNDS, NUM_ENVS, WORKERS (each scoring worker needs about 2 GB),
# SCREEN (attempts per checkpoint) and FINAL (attempts for the last comparison).
# TRAIN_ARGS is passed on to the trainer, such as "--gpu-ids None" for a CPU test.
# While training, the checkpoints of rounds CHECK_AT are scored with two workers.
# Fewer goals than MIN_GOALS percent ends the training, because it is getting worse.
# OUTPUT_FOLDER/TRAINED appears when the GPU is free again.
set -u
OUT="${1:?give an output folder}"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
RUNS="logs/rsl_rl/wonderduck_soccer"
left="${ROUNDS:-3000}"; envs="${NUM_ENVS:-4096}"; workers="${WORKERS:-6}"
rm -f "$OUT/TRAINED" "$OUT/STOPPED_EARLY" "$OUT/run.exit"
trap 'code=$?; echo $code >"$OUT/run.exit"; echo "$(date) ended, code $code"' EXIT
say() { echo "$(date) $*"; }
newest_run() { ls -td "$RUNS"/*_soccer 2>/dev/null | head -1; }
numbers() { ls "$1" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n; }

score() { # seed attempts output [policy] [workers]
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --frozen python -m mjlab_microduck.wonderduck.soccer.evaluate \
    --first-seed "$1" --attempts "$2" --workers "${5:-$workers}" --json "$3" ${4:+--soccer "$4"} \
    >>"$OUT/score.log" 2>&1 || say "scoring failed: $3"
}
early_check() { # Runs beside the training; ends it when a checkpoint plays badly.
  local before="$1" pid="$2" n dir goals
  for n in ${CHECK_AT:-500 1000 1500}; do
    while :; do
      dir=$(newest_run)
      [ -n "$dir" ] && [ "$dir" != "$before" ] && [ -f "$dir/model_$n.onnx" ] && break
      kill -0 "$pid" 2>/dev/null || return
      sleep 20
    done
    score 20000 "${SCREEN:-100}" "$OUT/check_$n.json" "$dir/model_$n.onnx" 2
    goals=$(python3 -c "import json,sys; print(round(100 * json.load(open(sys.argv[1]))['summary']['goal_rate']))" "$OUT/check_$n.json") || continue
    say "round $n: $goals% goals"
    if [ "$goals" -lt "${MIN_GOALS:-50}" ]; then
      say "getting worse, stopping"; touch "$OUT/STOPPED_EARLY"; kill -- "-$pid"; return
    fi
  done
}

# A crash continues from the last checkpoint, with fewer robots if memory ran out.
resume=(); dirs=(); at=0
for try in 1 2 3 4; do
  say "try $try: $envs robots, $left rounds ${resume[*]:-}"
  before=$(newest_run)
  setsid uv run --frozen train Mjlab-Soccer-Flat-Wonderduck --env.scene.num-envs "$envs" \
    --agent.max-iterations "$left" ${resume[@]+"${resume[@]}"} ${TRAIN_ARGS:-} >"$OUT/train_$try.log" 2>&1 &
  pid=$!
  early_check "$before" "$pid" & check=$!
  wait "$pid"; code=$?
  wait "$check"
  dir=$(newest_run)
  if [ -n "$dir" ] && [ "$dir" != "$before" ]; then
    last=$(numbers "$dir" | tail -1)
    if [ -n "$last" ]; then
      dirs+=("$dir"); left=$((left - last + at)); at=$last
      resume=(--agent.resume True --agent.load-run "$(basename "$dir")" --agent.load-checkpoint "model_$last.pt")
    fi
  fi
  [ $code -eq 0 ] || [ -f "$OUT/STOPPED_EARLY" ] && break
  say "training stopped with code $code"
  grep -qi "out of memory\|failed to allocate" "$OUT/train_$try.log" && envs=2048
  [ "$left" -lt 250 ] && break
  sleep 60
done
touch "$OUT/TRAINED"
[ ${#dirs[@]} -gt 0 ] || { say "no checkpoints were made"; exit 1; }

mkdir -p "$OUT/screen"; : >"$OUT/screen/list.txt"
for dir in "${dirs[@]}"; do
  for n in $(numbers "$dir"); do
    score 20000 "${SCREEN:-100}" "$OUT/screen/model_$n.json" "$dir/model_$n.onnx"
    echo "$OUT/screen/model_$n.json $dir/model_$n.onnx" >>"$OUT/screen/list.txt"
  done
done
best=$(python3 - "$OUT/screen/list.txt" <<'P'
import json, os, sys
rows = {}
for line in open(sys.argv[1]):
    file, policy = line.split()
    if os.path.exists(file):
        rows[policy] = json.load(open(file))["summary"]
for policy, row in rows.items():
    print(policy, row["outcomes"], file=sys.stderr)
if rows:
    # Neighbouring checkpoints are alike, so average them to be less fooled by luck.
    names = list(rows)
    def smooth(i):
        near = [rows[n]["goal_rate"] for n in names[max(i - 1, 0):i + 2]]
        return sum(near) / len(near)
    print(names[max(range(len(names)), key=smooth)])
P
)
[ -n "$best" ] || { say "nothing was scored"; exit 1; }
say "picked $best"
echo "$best" >"$OUT/picked.txt"; cp "$best" "$OUT/policy.onnx"
# Seeds that nothing was chosen on, the same for both.
score 30000 "${FINAL:-400}" "$OUT/learned.json" "$best"
score 30000 "${FINAL:-400}" "$OUT/planner.json"
say "learned: $(head -c 400 "$OUT/learned.json" | tr -d '\n ')"
say "planner: $(head -c 400 "$OUT/planner.json" | tr -d '\n ')"
touch "$OUT/SCORED"
