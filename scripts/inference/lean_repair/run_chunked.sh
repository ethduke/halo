#!/bin/bash
# Generate the answers to <run dir>/<tag>.requests.jsonl through modal_generate.py in chunks of CHUNK requests, so a
# preempted container or a failed call loses one chunk instead of the run. A rerun skips the chunks already written.
#
#   bash run_chunked.sh <run dir> <tag> <seed offset>
#
# Each chunk's seed is base_rate.yaml's seed + <seed offset> + 1000 x the chunk's index, so no two requests of a run,
# nor of two runs given offsets 100,000 apart, share a seed. MODAL and PYTHON name the Modal client and an interpreter
# with pyyaml; MODEL_KEY picks the config's model entry (default inkling2-mini-hf-low); CONFIG names the sampling
# settings (default base_rate.yaml beside this script); TRIES caps the attempts per chunk.
set -uo pipefail
run=$1 tag=$2 offset=$3
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
MODAL=${MODAL:-modal} PYTHON=${PYTHON:-python3} MODEL_KEY=${MODEL_KEY:-inkling2-mini-hf-low}
CHUNK=${CHUNK:-200} TRIES=${TRIES:-3} CONFIG=${CONFIG:-$here/base_rate.yaml}
chunks=$run/chunks.$tag
mkdir -p "$chunks"
[ -e "$chunks/req.00" ] || split -l "$CHUNK" -d -a 2 "$run/$tag.requests.jsonl" "$chunks/req."
for requests in "$chunks"/req.??; do
  n=${requests##*.} out=$chunks/gen.${requests##*.}.jsonl
  [ -s "$out" ] && continue
  "$PYTHON" -c "import sys, yaml; c = yaml.safe_load(open(sys.argv[1])); c['seed'] += int(sys.argv[2]); yaml.safe_dump(c, open(sys.argv[3], 'w'))" \
    "$CONFIG" $((offset + 10#$n * 1000)) "$chunks/config.$n.yaml"
  for try in $(seq 1 "$TRIES"); do
    (cd "$repo" && MODAL_IMAGE_BUILDER_VERSION=2025.06 "$MODAL" run "$here/modal_generate.py::generate" \
      --requests "$requests" --output "$out.partial" --config "$chunks/config.$n.yaml" --model-key "$MODEL_KEY") \
      > "$chunks/log.$n" 2>&1
    if [ -s "$out.partial" ] && [ "$(wc -l < "$out.partial")" -eq "$(wc -l < "$requests")" ]; then
      mv "$out.partial" "$out"
      echo "chunk $n done"
      break
    fi
    echo "chunk $n try $try failed: $(tail -c 300 "$chunks/log.$n" | tr '\n' ' ')"
  done
  [ -s "$out" ] || { echo "chunk $n failed $TRIES times, stopping" >&2; exit 1; }
done
cat "$chunks"/gen.??.jsonl > "$run/$tag.generations.jsonl"
echo "ALL DONE $(wc -l < "$run/$tag.generations.jsonl") rows"
