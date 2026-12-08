#!/bin/bash
# The strict Lean checker (check_proofs.py) as a Hugging Face Jobs CPU job, in place of modal_check.py: a public
# python:3.12-slim container installs elan, sets up the profile's toolchain, Mathlib cache and REPL
# (setup_toolchain.py), then checks the rows. Input and verdicts travel through the private bucket hf_job.sh uses.
#
#   LEAN_CHECKER_ROOT=<checker root> bash hf_check.sh <job> <check_input.jsonl> <verdicts.jsonl> [profile]
#
# The profile defaults to v4.22.0-rc4, as modal_check.py. HF_FLAVOR picks the hardware (default cpu-performance:
# 32 vCPU, 256 GB), WORKERS the parallel REPLs (default 8, each capped at 24 GB as in modal_check.py), JOB_HOURS
# the timeout (default 2), CHECK_ARGS extra check_proofs.py arguments (e.g. --reference_field correct_proof). The call blocks until the job ends and fails unless every row has a verdict.
set -euo pipefail
job=${1:?job name} input=${2:?check_input.jsonl} output=${3:?verdicts.jsonl} profile=${4:-v4.22.0-rc4}
[[ $job =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "job name: lowercase letters, digits and dashes" >&2; exit 2; }
checker=$(cd "${LEAN_CHECKER_ROOT:?the checker root}" && pwd)
hf() { uvx --from 'huggingface_hub>=1.8.0' hf "$@"; }
user=$(hf auth whoami | sed -n 's/^user=//p; s/^.*user: *//p' | head -1)
bucket=${HF_BUCKET:-$user/halo-runs}
workers=${WORKERS:-8}
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/checker"
cp -R "$checker/scripts" "$stage/checker/"
cp "$input" "$stage/input.jsonl"
hf buckets sync "$stage" "hf://buckets/$bucket/jobs/$job" --quiet 2>/dev/null || hf buckets sync "$stage" "hf://buckets/$bucket/jobs/$job"
root=/mnt/halo/jobs/$job
run="set -euo pipefail
apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none >/dev/null
export PATH=/root/.elan/bin:\$PATH PYTHONPATH=.
cp -R $root/checker /checker && cd /checker && mkdir -p $root/out
python scripts/environments/lean/setup_toolchain.py --root /lean --profile $profile
python scripts/environments/lean/check_proofs.py --root /lean --profile $profile --input $root/input.jsonl \
  --output /tmp/verdicts.jsonl --candidate_field response --id_field id --workers $workers --memory_limit_mb 24000 \
  --memory_budget_mb $((workers * 24000)) --max_commands_per_repl 24 ${CHECK_ARGS:-}
cp /tmp/verdicts.jsonl $root/out/verdicts.jsonl"
id=$(hf jobs run --detach --name "$job" --flavor "${HF_FLAVOR:-cpu-performance}" --timeout "${JOB_HOURS:-2}h" \
  -v "hf://buckets/$bucket:/mnt/halo" python:3.12-slim -- bash -c "$run" | sed -n 's/^id=\([^ ]*\).*/\1/p; s/^Job started with ID: *//p' | head -1)
[ -n "$id" ] || { echo "no job id" >&2; exit 1; }
echo "job $id"
hf jobs wait "$user/$id" >/dev/null 2>&1 || true
hf buckets sync "hf://buckets/$bucket/jobs/$job/out" "$stage/out" --quiet 2>/dev/null || true
rows=$(grep -c . "$input"); got=$(grep -c . "$stage/out/verdicts.jsonl" 2>/dev/null || echo 0)
if [ "$got" -ne "$rows" ]; then hf jobs logs "$user/$id" 2>&1 | tail -20 >&2; echo "$rows rows in, $got verdicts out" >&2; exit 1; fi
cp "$stage/out/verdicts.jsonl" "$output"
echo "$got verdicts"
