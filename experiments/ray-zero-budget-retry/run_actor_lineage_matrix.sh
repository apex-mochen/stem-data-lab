#!/usr/bin/env bash
set -euo pipefail

base=$1
replay=$2
shard=$3
out=$4
mkdir -p "$out"
sessions=$(mktemp -d /tmp/r68782.XXXXXX)
export RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

for spec in baseline:0 candidate:0 candidate:1 baseline:1; do
    variant=${spec%:*}
    threaded=${spec#*:}
    metadata=()
    if [[ $threaded == 1 ]]; then metadata=(--threaded); fi
    deps="$base/linux-deps"
    if [[ $variant == candidate ]]; then deps="$replay/candidate"; fi
    label="$variant-$threaded"
    export RAY_DATA_METADATA_PREFETCH_ON_THREAD="$threaded"
    export PYTHONPATH="$replay:$deps:$base/linux-http-deps"
    export RAY_TMPDIR="$sessions/$label"
    mkdir -p "$RAY_TMPDIR"
    if ! timeout 125 "$base/.venv/bin/python" -u "$replay/actor_lineage_pipeline.py" \
        --variant "$variant" "${metadata[@]}" --shard "$shard" --output "$out/$label.json" \
        > "$out/$label.log" 2>&1; then
        tail -50 "$out/$label.log"
        exit 1
    fi
    tail -1 "$out/$label.log"
done
