#!/bin/bash
# One GPU job in the Halo image on Hugging Face Jobs, with the interface of brev_job.sh. Its code, inputs and output
# live in a private Storage Bucket mounted at /mnt/halo; the model cache stays on the job's own disk. No token is
# passed to the job: the image and the model are public.
#
#   bash hf_job.sh start <job> [input file or directory ...] -- '<command>'
#   bash hf_job.sh wait  <job> <local directory>     # follows the job, then fetches its output
#   bash hf_job.sh fetch <job> <local directory>
#
# <command> runs from the root of the image's Halo checkout with CODE (the .py and .yaml files of
# scripts/training/lean_repair and scripts/inference/lean_repair), JOB_INPUT, JOB_OUTPUT and JOBS set as brev_job.sh
# sets them, and `apply_overlay`, which lays the checkout's OVERLAY_FILES over the Halo the image imports (a settings
# file's `overlay: true`). Quote it once so the variables expand in the job:
#
#   bash hf_job.sh start sft-x scripts/training/lean_repair/sft_x.yaml rows.jsonl -- \
#     'apply_overlay && python $CODE/run_sft.py --settings $JOB_INPUT/sft_x.yaml --output $JOB_OUTPUT'
#
# HF_BUCKET names the bucket (default <user>/halo-runs, created private), HF_FLAVOR the hardware (default h200),
# HALO_IMAGE the image (default the Hopper 1.3.0 pin, as h200 needs) and JOB_HOURS the timeout (default 3).
set -euo pipefail
action=${1:?start, wait or fetch} job=${2:?job name}
shift 2
[[ $job =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "job name: lowercase letters, digits and dashes" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
hf() { uvx --from 'huggingface_hub>=1.8.0' hf "$@"; }
user=$(hf auth whoami | sed -n 's/^user=//p; s/^.*user: *//p' | head -1)
bucket=${HF_BUCKET:-$user/halo-runs}
remote=hf://buckets/$bucket/jobs/$job
image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
overlay_files=(halo/data/completion_spans.py halo/data/chat_render.py)

case $action in
start)
  [[ ${1:-} == -- ]] && shift || true
  inputs=()
  while [[ $# -gt 0 && $1 != -- ]]; do inputs+=("$1"); shift; done
  [[ ${1:-} == -- ]] || { echo "start: give the command after --" >&2; exit 2; }
  command=${2:?command after --}
  stage=$(mktemp -d)
  trap 'rm -rf "$stage"' EXIT
  mkdir -p "$stage/code" "$stage/input" "$stage/overlay"
  cp "$repo"/scripts/training/lean_repair/*.{py,yaml} "$repo"/scripts/inference/lean_repair/*.{py,yaml} "$stage/code/"
  for f in "${overlay_files[@]}"; do mkdir -p "$stage/overlay/$(dirname "$f")"; cp "$repo/$f" "$stage/overlay/$f"; done
  for input in "${inputs[@]}"; do cp -R "$input" "$stage/input/"; done
  hf buckets info "$bucket" >/dev/null 2>&1 || hf buckets create "$bucket" --private
  hf buckets sync "$stage" "$remote" --quiet 2>/dev/null || hf buckets sync "$stage" "$remote"
  root=/mnt/halo/jobs/$job
  prelude="set -euo pipefail; cd /workspace; mkdir -p \$JOB_OUTPUT
apply_overlay() { package=\$(dirname \"\$(python -P -c 'import halo; print(halo.__path__[0])')\");
  for f in ${overlay_files[*]}; do cp $root/overlay/\$f \$package/\$f; echo overlaid \$package/\$f; done; }"
  hf jobs run --detach --name "$job" --flavor "${HF_FLAVOR:-h200}" --timeout "${JOB_HOURS:-3}h" \
    -e CODE=$root/code -e JOB_INPUT=$root/input -e JOB_OUTPUT=$root/out -e JOBS=/mnt/halo/jobs \
    -e HF_HOME=/tmp/hf -e TMPDIR=/tmp -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "hf://buckets/$bucket:/mnt/halo" \
    "$image" -- bash -c "$prelude
$command 2>&1 | tee \$JOB_OUTPUT/job.log; exit \${PIPESTATUS[0]}"
  ;;
wait)
  id=$(hf jobs ps -a --filter "label=name=$job" -q 2>/dev/null | head -1)
  [[ -n $id ]] || id=$(hf jobs ps -a | awk -v j="$job" '$0 ~ j {print $1; exit}')
  hf jobs logs --follow "$id" || true
  hf jobs inspect "$id" | grep -E '"stage"|"message"' || true
  exec bash "$0" fetch "$job" "${1:?local directory}"
  ;;
fetch)
  mkdir -p "${1:?local directory}"
  hf buckets sync "$remote/out" "$1"
  ;;
*) echo "action: start, wait or fetch" >&2; exit 2 ;;
esac
