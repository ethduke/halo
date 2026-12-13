#!/bin/bash
# The Lean proof-repair eval for one model: the frozen fresh items (competition/lean_repair/fresh_eval64.jsonl) answered
# at reasoning_effort low within 4,096 new tokens, up to --rounds rounds of compiler feedback, strict-checked on Lean
# 4.33.1 by the repo's own checker (scripts/environments/lean). Runs from a clean checkout on the Halo image with no
# token: Lean, Mathlib's cache and the REPL download from public sources into LEAN_ROOT while the model generates, and
# every visible GPU answers a contiguous shard. Prints the score JSON; every file lands in --out.
#
#   bash scripts/inference/lean_repair/eval_command.sh --seed 1 [--adapter <dir or Hub id>] [--rounds 1] \
#       [--items <items.jsonl>] [--out <dir>] [--projects <dir>]
#
# --projects is for items made by axiom_port_items.py, each one declaration of a repository file: <dir>/<project> holds
# that repository's Lake project, built against the profile's Mathlib, and each item is checked inside its own.
#
# LEAN_ROOT (default /tmp/lean-repair-eval/lean) is reused when it already holds the install; BATCH_SIZE (default 32)
# is round 1's batch, halved each later round down to 8, since repair prompts carry earlier attempts; CHECK_WORKERS (default 8, each REPL capped at 24 GB) bound GPU and host memory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
seed=1 adapter="" rounds=1 items=$repo/competition/lean_repair/fresh_eval64.jsonl out="" projects=""
while [ $# -gt 0 ]; do
  case $1 in
    --seed) seed=$2; shift 2 ;;
    --adapter) adapter=$2; shift 2 ;;
    --rounds) rounds=$2; shift 2 ;;
    --items) items=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --projects) projects=$2; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
out=${out:-/tmp/lean-repair-eval/seed$seed${adapter:+-adapter}}
lean_root=${LEAN_ROOT:-/tmp/lean-repair-eval/lean}
checker=${LEAN_CHECKER_ROOT:-$repo}
profile=v4.33.1
workers=${CHECK_WORKERS:-8}
mkdir -p "$out" "$lean_root"
cp "$items" "$out/items.jsonl"

lean_pid=""
if [ ! -s "$lean_root/$profile/install.json" ]; then
  (
    command -v elan >/dev/null || curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
      | sh -s -- -y --default-toolchain none >/dev/null
    cd "$checker" && PATH=$HOME/.elan/bin:$PATH PYTHONPATH=. \
      python scripts/environments/lean/setup_toolchain.py --root "$lean_root" --profile "$profile"
  ) > "$out/lean_setup.log" 2>&1 &
  lean_pid=$!
fi

python - "$here/base_rate.yaml" "$out/config.yaml" "$seed" <<'PY'
import sys, yaml
config = yaml.safe_load(open(sys.argv[1]))
config["seed"] += 100000 * int(sys.argv[3])
config["max_tokens"] = 4096
yaml.safe_dump(config, open(sys.argv[2], "w"))
PY

gpus=$(nvidia-smi -L | wc -l)
for round in $(seq 1 "$rounds"); do
  python "$here/repair_rounds.py" requests --run "$out" --round "$round" >/dev/null
  shards=$(python - "$out" "$round" "$gpus" <<'PY'
import sys, yaml, math
out, rnd, gpus = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
reqs = open(f"{out}/round{rnd}.requests.jsonl").read().splitlines()
size = max(1, math.ceil(len(reqs) / gpus))
config = yaml.safe_load(open(f"{out}/config.yaml"))
n = 0
for k, start in enumerate(range(0, len(reqs), size)):
    open(f"{out}/round{rnd}.shard{k}.requests.jsonl", "w").write("\n".join(reqs[start:start + size]) + "\n")
    shard = dict(config, seed=config["seed"] + start)
    yaml.safe_dump(shard, open(f"{out}/round{rnd}.shard{k}.config.yaml", "w"))
    n += 1
print(n)
PY
)
  batch=$(( ${BATCH_SIZE:-32} >> (round - 1) )); [ "$batch" -lt 8 ] && batch=8
  pids=()
  for k in $(seq 0 $((shards - 1))); do
    CUDA_VISIBLE_DEVICES=$k python "$here/generate_transformers.py" --requests "$out/round$round.shard$k.requests.jsonl" \
      --output "$out/round$round.shard$k.generations.jsonl" --config "$out/round$round.shard$k.config.yaml" \
      --model-key inkling2-mini-low --max-tokens 4096 --batch-size "$batch" ${adapter:+--adapter "$adapter"} \
      > "$out/round$round.shard$k.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || { echo "a generation shard failed, see $out/round$round.shard*.log" >&2; exit 1; }; done
  cat "$out"/round$round.shard*.generations.jsonl > "$out/round$round.generations.jsonl"
  if [ -n "$lean_pid" ]; then
    wait "$lean_pid" || { echo "Lean setup failed, see $out/lean_setup.log" >&2; exit 1; }
    lean_pid=""
  fi
  python "$here/repair_rounds.py" check-input --run "$out" --round "$round" >/dev/null
  check() {  # <input> <output> [check_proofs.py arguments]
    (cd "$checker" && PATH=$HOME/.elan/bin:$PATH PYTHONPATH=. python scripts/environments/lean/check_proofs.py \
      --root "$lean_root" --profile "$profile" --input "$1" --output "$2" --candidate_field response --id_field id \
      --workers "$workers" --memory_limit_mb 24000 --memory_budget_mb $((workers * 24000)) \
      --max_commands_per_repl 24 "${@:3}")
  }
  if [ -z "$projects" ]; then
    check "$out/round$round.check_input.jsonl" "$out/round$round.verdicts.jsonl" > "$out/round$round.check.log" 2>&1
  else
    : > "$out/round$round.verdicts.jsonl"
    for project in $(python -c 'import json, sys; print(*sorted({json.loads(l)["project"] for l in open(sys.argv[1])}))' \
        "$out/round$round.check_input.jsonl"); do
      python -c 'import json, sys; sys.stdout.writelines(l for l in open(sys.argv[1]) if json.loads(l)["project"] == sys.argv[2])' \
        "$out/round$round.check_input.jsonl" "$project" > "$out/round$round.$project.check_input.jsonl"
      check "$out/round$round.$project.check_input.jsonl" "$out/round$round.$project.verdicts.jsonl" \
        --project_dir "$projects/$project" --context_field context --timeout 600 \
        > "$out/round$round.$project.check.log" 2>&1
      cat "$out/round$round.$project.verdicts.jsonl" >> "$out/round$round.verdicts.jsonl"
    done
  fi
done
python "$here/repair_rounds.py" score --run "$out" --config "$out/config.yaml"
