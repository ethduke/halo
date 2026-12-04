#!/bin/bash
# One GPU job at a time in the Halo image on a Brev instance, driven from this machine over the SSH alias that
# `brev refresh` writes. No token travels: the image and the model are public, and the job's files go by rsync.
#
#   bash brev_job.sh start <job> [input file or directory ...] -- '<command>'
#   bash brev_job.sh wait  <job> <local directory>     # follows the job, then fetches its output
#   bash brev_job.sh fetch <job> <local directory>
#
# <command> runs from the root of the image's Halo checkout with these variables set: CODE (the .py and .yaml files of
# scripts/training/lean_repair and scripts/inference/lean_repair), JOB_INPUT (the inputs named at start), JOB_OUTPUT
# (what fetch brings back), JOBS (every job's directory) and MODELS (for merged
# checkpoints and anything else too large to fetch). Quote it once so they expand on the instance:
#
#   bash brev_job.sh start sft-smoke scripts/training/lean_repair/sft_smoke.yaml -- \
#     'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python $CODE/run_sft.py --settings $JOB_INPUT/sft_smoke.yaml --output $JOB_OUTPUT'
#   bash brev_job.sh start merge-smoke -- \
#     'python scripts/after_training/merge_peft_adapters.py --adapter_dir $JOBS/sft-smoke/out/checkpoints/checkpoint-4 --output_dir $MODELS/sft-smoke'
#   bash brev_job.sh start gen-round1 <run>/round1.requests.jsonl -- \
#     'python $CODE/generate_transformers.py --requests $JOB_INPUT/round1.requests.jsonl --output $JOB_OUTPUT/generations.jsonl --config $CODE/base_rate.yaml --model-key inkling2-mini --model $MODELS/sft-smoke'
#
# BREV_INSTANCE names the instance (default halo-mini), HALO_IMAGE the image (default the Hopper 1.3.0 pin; a B200
# takes blackwell-1.3.0), BREV_SCRATCH the scratch directory under the instance's home (default workspace/halo-scratch,
# which Brev keeps across a stop), JOB_HOURS the hours after which the job is killed (default 3), BREV_MIN_FREE_GB the free disk a start needs (default 100) and LEDGER the file
# that collects each job's seconds. BREV_STOP_AFTER=1 makes `wait` stop the instance once the output is fetched.
# The instance bills from start to stop, so the ledger's job seconds are a lower bound of what was paid for.
set -euo pipefail
action=${1:?start, wait or fetch} job=${2:?job name}
shift 2
[[ $job =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "job name: lowercase letters, digits and dashes" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
instance=${BREV_INSTANCE:-halo-mini}
image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
scratch=${BREV_SCRATCH:-workspace/halo-scratch}
remote_job=$scratch/jobs/$job

# Refuses a host the image cannot run on, a GPU or a disk already in use, and a second job; then starts the container.
start_on_instance() {
  ssh "$instance" bash -s -- "$scratch" "$job" "$image" "${JOB_HOURS:-3}" "${BREV_MIN_FREE_GB:-100}" <<'REMOTE'
set -euo pipefail
scratch=$HOME/$1 job=$2 image=$3 hours=$4 min_free=$5
dir=$scratch/jobs/$job
[ "$(uname -m)" = x86_64 ] || { echo "the Halo images are x86_64 only, this host is $(uname -m)" >&2; exit 1; }
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[ "${driver%%.*}" -ge 580 ] || { echo "NVIDIA driver $driver is older than R580, which the image's CUDA 13 needs" >&2; exit 1; }
[ "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" -eq 1 ] || { echo "expected one GPU" >&2; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -lt 2000 ] || { echo "the GPU already holds $used MiB" >&2; exit 1; }
running=$(docker ps --filter label=halo-brev-job --format '{{.Names}}')
[ -z "$running" ] || { echo "job $running is still running" >&2; exit 1; }
[ ! -e "$dir/started" ] || { echo "job $job already ran here; pick another name" >&2; exit 1; }
mkdir -p "$scratch/hf" "$scratch/tmp" "$scratch/models" "$dir/in" "$dir/out"
free=$(df -BG --output=avail "$scratch" | tail -1 | tr -dc 0-9)
[ "$free" -ge "$min_free" ] || { echo "only $free GB free under $scratch" >&2; exit 1; }
docker run -d --rm --name "$job" --label halo-brev-job --gpus all --shm-size=16g \
  -e HF_HOME="$scratch/hf" -e HF_DATASETS_CACHE="$scratch/hf/datasets" -e TMPDIR="$scratch/tmp" \
  -e HALO_DATA_ROOT="$scratch" -e CODE="$scratch/code" -e JOBS="$scratch/jobs" -e MODELS="$scratch/models" \
  -e JOB="$dir" -e JOB_INPUT="$dir/in" -e JOB_OUTPUT="$dir/out" -e JOB_HOURS="$hours" \
  -v "$scratch:$scratch" -w /workspace "$image" \
  bash -lc 'date +%s > $JOB/started; timeout ${JOB_HOURS}h bash $JOB/in/command.sh > $JOB/job.log 2>&1; echo $? > $JOB/exit_code; date +%s > $JOB/finished'
REMOTE
}

# finished, running, or lost when the container is gone and left no exit code (a stopped instance, a killed container).
job_state() {
  ssh "$instance" bash -s -- "$remote_job" "$job" <<'REMOTE'
if [ -e "$HOME/$1/finished" ]; then echo finished
elif [ -n "$(docker ps -q --filter "name=^$2\$")" ]; then echo running; tail -n 1 "$HOME/$1/job.log" 2>/dev/null
else echo lost
fi
REMOTE
}

fetch() {
  local target=${1:?local directory}
  mkdir -p "$target"
  rsync -a "$instance:$remote_job/out/" "$target/"
  rsync -a --include='job.log' --include='started' --include='finished' --include='exit_code' --exclude='*' \
    "$instance:$remote_job/" "$target/"
  if [ -s "$target/finished" ]; then
    printf '{"job": "brev:%s", "wall_seconds": %d, "at": "%s"}\n' "$job" \
      $(($(cat "$target/finished") - $(cat "$target/started"))) "$(date +%FT%T%z)" >> "${LEDGER:-$target/gpu_ledger.jsonl}"
    echo "exit code $(cat "$target/exit_code"), output in $target"
    return "$(cat "$target/exit_code")"
  fi
  echo "job $job has not finished; fetched what it wrote so far"
}

case $action in
  start)
    inputs=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do inputs+=("$1"); shift; done
    [ "${1:-}" = -- ] && [ $# -eq 2 ] || { echo "end the inputs with -- and one quoted command" >&2; exit 2; }
    staged=$(mktemp -d)
    trap 'rm -rf "$staged"' EXIT
    printf '%s\n' "$2" > "$staged/command.sh"
    ssh "$instance" mkdir -p "$scratch/code" "$remote_job/in"
    rsync -a --delete --include='*.py' --include='*.yaml' --exclude='*' \
      "$repo/scripts/training/lean_repair/" "$repo/scripts/inference/lean_repair/" "$instance:$scratch/code/"
    rsync -a "$staged/command.sh" ${inputs[@]+"${inputs[@]}"} "$instance:$remote_job/in/"
    start_on_instance
    echo "started $job on $instance; follow it with: bash $0 wait $job <local directory>"
    ;;
  wait)
    target=${1:?local directory}
    # An unreachable instance is asked again, never read as a finished job: the stop below would kill a running one.
    while true; do
      state=$(job_state) || state=unreachable
      echo "$(date +%T) $state"
      case ${state%%$'\n'*} in finished | lost) break ;; esac
      sleep "${BREV_POLL_SECONDS:-60}"
    done
    code=0
    fetch "$target" || code=$?
    [ "$state" = finished ] || { echo "job $job is lost: no running container and no exit code" >&2; code=1; }
    if [ "${BREV_STOP_AFTER:-0}" = 1 ]; then brev stop "$instance"; fi
    exit "$code"
    ;;
  fetch)
    fetch "${1:?local directory}"
    ;;
  *)
    echo "unknown action $action: start, wait or fetch" >&2
    exit 2
    ;;
esac
