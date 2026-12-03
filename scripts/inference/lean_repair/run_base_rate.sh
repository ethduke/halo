#!/bin/bash
# Base rate of one model on the items of a run directory: each round generates on a Modal GPU, then checks on a
# Modal CPU container (modal_check.py), so no Lean process runs on this machine.
#
#   bash run_base_rate.sh <model key of base_rate.yaml> <run dir holding items.jsonl> <checker root>
#
# <checker root> holds the strict checker as scripts/environments/lean/check_proofs.py. MODAL and PYTHON name the
# Modal client and an interpreter with pyyaml; LEDGER names the file that collects each GPU job's wall time; ROUNDS
# stops after fewer rounds than base_rate.yaml sets, and a later run without it continues from there.
set -euo pipefail
model=$1 run=$2 checker=$3
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
MODAL=${MODAL:-modal} PYTHON=${PYTHON:-python3}
config=$here/base_rate.yaml
rounds=${ROUNDS:-$("$PYTHON" -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['rounds'])" "$config")}

# Stops the Modal run at the first container that fails to start, which Modal would otherwise retry.
guarded_modal() {
  local log=$1 entry=$2; shift 2
  (cd "$repo" && MODAL_IMAGE_BUILDER_VERSION=2025.06 LEAN_CHECKER_ROOT="$checker" exec "$MODAL" run "$entry" "$@") > "$log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 10
    if grep -q "failed during startup" "$log"; then
      kill -INT $pid; sleep 15; kill $pid 2>/dev/null || true
      echo "stopped: a container failed to start, see $log" >&2
      return 1
    fi
  done
  wait $pid
}

# A step whose output exists is skipped, so a rerun after an interruption resumes where it stopped; generations and
# verdicts are written under a temporary name and renamed when complete.
for round in $(seq 1 "$rounds"); do
  generations=$run/round$round.generations.jsonl verdicts=$run/round$round.verdicts.jsonl
  "$PYTHON" "$here/repair_rounds.py" requests --run "$run" --round "$round"
  [ -s "$run/round$round.requests.jsonl" ] || break
  if [ ! -e "$generations" ]; then
    guarded_modal "$run/round$round.modal.log" "$here/modal_generate.py::generate" --requests "$run/round$round.requests.jsonl" \
      --output "$generations.partial" --config "$config" --model-key "$model" \
      --ledger "${LEDGER:-$run/gpu_ledger.jsonl}"
    mv "$generations.partial" "$generations"
  fi
  if [ ! -e "$verdicts" ]; then
    "$PYTHON" "$here/repair_rounds.py" check-input --run "$run" --round "$round"
    guarded_modal "$run/round$round.check.log" "$here/modal_check.py" \
      --input "$run/round$round.check_input.jsonl" --output "$verdicts.partial"
    mv "$verdicts.partial" "$verdicts"
  fi
done
"$PYTHON" "$here/repair_rounds.py" score --run "$run" --config "$config"
