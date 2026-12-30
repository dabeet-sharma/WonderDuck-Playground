#!/usr/bin/env bash
# Waits for the headstand job, trains basketball steering, then tests it.
set -u
export PATH="$HOME/.local/bin:$PATH"
START="${START:-/mnt/d/WonderDuck-Playground/basketball-results/model_4000.pt}"
MAIN="$HOME/wonderduck-playground"; TREE="$HOME/wonderduck-steer"; OUT="$HOME/steer-logs"
RUNS="$TREE/logs/rsl_rl/wonderduck_basketball"
ROUNDS="${ROUNDS:-4000}"; POLL="${POLL:-60}"
mkdir -p "$OUT"; cd "$TREE" || exit 1
exec >>"$OUT/run.log" 2>&1
exec 9>"$OUT/lock"; flock -n 9 || { echo "already running"; exit 1; }
rm -f "$OUT/run.exit"
trap 'code=$?; echo $code >"$OUT/run.exit"; echo "$(date) ended, code $code"' EXIT
say() { echo "$(date) $*"; }

# Start on the finish file. If the headstand script itself is gone for 60 checks
# in a row without leaving that file, it died, so start anyway.
say "waiting for the headstand"
gone=0
until [ -f "$MAIN/HEADSTAND_DONE" ]; do
  if pgrep -f run_headstand.sh >/dev/null; then gone=0; else gone=$((gone + 1)); fi
  [ "$gone" -ge 60 ] && { say "headstand script gone for 60 checks, going on"; break; }
  sleep "$POLL"
done
# Up to 30 checks for the graphics card to empty.
for _ in $(seq 30); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "${used:-0}" -lt 5000 ] && break
  sleep "$POLL"
done
say "GPU memory in use: ${used:-?} MB"

newest_run() { ls -td "$RUNS"/*_basketball_steer 2>/dev/null | head -1; }
numbers() { ls "$1" | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n; }
left=$ROUNDS; envs=4096; from="$START"; dirs=(); ok=0
for try in 1 2 3 4; do
  say "try $try: $envs robots, $left rounds, from $from"
  before=$(newest_run)
  NUM_ENVS=$envs bash experiments/basketball/train_steer.sh "$from" \
    --agent.max-iterations "$left" >"$OUT/train_$try.log" 2>&1
  code=$?
  dir=$(newest_run)
  if [ -n "$dir" ] && [ "$dir" != "$before" ]; then
    first=$(numbers "$dir" | head -1); last=$(numbers "$dir" | tail -1)
    if [ -n "$last" ]; then
      dirs+=("$dir")
      if [ "$last" -gt "$first" ]; then from="$dir/model_$last.pt"; left=$((left - last + first)); fi
    fi
  fi
  [ $code -eq 0 ] && { ok=1; break; }
  say "training stopped with code $code"
  grep -qi "out of memory\|failed to allocate" "$OUT/train_$try.log" && envs=2048
  [ "$left" -lt 250 ] && { ok=1; break; }
  sleep "$POLL"
done
[ ${#dirs[@]} -gt 0 ] || { say "no checkpoints were made"; exit 1; }

# Screen every 500 rounds plus the last on one seed, then test the pick and the
# old policy on seeds that nothing was chosen on.
test_one() { # checkpoint seed output
  uv run --frozen python scripts/eval_basketball.py "$1" --seed "$2" --num-envs 1024 --seconds 60 \
    --out "$3" >"$OUT/eval.log" 2>&1 || say "test failed: $1 seed $2"
}
mkdir -p "$OUT/screen" "$OUT/final"
test_one "$START" 1000 "$OUT/screen/old.json"
: >"$OUT/screen/list.txt"
part=0
for dir in "${dirs[@]}"; do
  part=$((part + 1)); last=$(numbers "$dir" | tail -1)
  for n in $(numbers "$dir"); do
    if [ $((n % 500)) -eq 0 ] || [ "$n" = "$last" ]; then
      test_one "$dir/model_$n.pt" 1000 "$OUT/screen/run${part}_$n.json"
      echo "run${part}_$n $dir/model_$n.pt" >>"$OUT/screen/list.txt"
    fi
  done
done
best=$(python3 - "$OUT/screen" <<'P'
import json, pathlib, sys
folder = pathlib.Path(sys.argv[1])
rows = []
for line in (folder / "list.txt").read_text().splitlines():
    name, path = line.split(maxsplit=1)
    file = folder / f"{name}.json"
    if file.exists():
        r = json.loads(file.read_text())
        rows.append((r["survived"]["60s"] / r["trials"], sum(r["share_of_command_followed"].values()) / 3, path))
for row in rows:
    print("up %.3f followed %.3f %s" % row, file=sys.stderr)
steady = [row for row in rows if row[0] >= 0.93]
if rows:
    print(max(steady, key=lambda r: r[1])[2] if steady else max(rows)[2])
P
)
say "picked: $best"
[ -n "$best" ] || exit 1
echo "$best" >"$OUT/picked.txt"
for seed in 707 808 909; do
  test_one "$best" $seed "$OUT/final/new_seed$seed.json"
  test_one "$START" $seed "$OUT/final/old_seed$seed.json"
done
touch "$MAIN/STEER_DONE"
[ $ok -eq 1 ]
