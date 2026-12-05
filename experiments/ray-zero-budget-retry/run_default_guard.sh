#!/usr/bin/env bash
set -euo pipefail

replay=$1
base=$2
out=$3
mkdir -p "$out"
sessions=$(mktemp -d /tmp/r68782dg.XXXXXX)
export RAY_USAGE_STATS_ENABLED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

for spec in paused:baseline:0 paused:candidate:0 waiting:candidate:0 waiting:baseline:0 paused:candidate:1 paused:baseline:1 waiting:baseline:1 waiting:candidate:1; do
    IFS=: read -r consumer variant threaded <<< "$spec"
    settings=()
    if [[ $threaded == 1 ]]; then settings+=(--threaded); fi
    if [[ $consumer == waiting ]]; then settings+=(--consumer-waiting); fi
    deps="$base/linux-deps"
    if [[ $variant == candidate ]]; then deps="$replay/candidate"; fi
    label="$consumer-$variant-$threaded"
    export RAY_DATA_METADATA_PREFETCH_ON_THREAD="$threaded"
    export PYTHONPATH="$replay:$deps:$base/linux-http-deps"
    export RAY_TMPDIR="$sessions/$label"
    mkdir -p "$RAY_TMPDIR"
    echo "Starting $label"
    if ! timeout 125 "$base/.venv/bin/python" -u "$replay/default_guard.py" --variant "$variant" "${settings[@]}" --shard "$base/shards/00.parquet" --output "$out/$label.json" > "$out/$label.log" 2>&1; then
        tail -40 "$out/$label.log"
        exit 1
    fi
    tail -1 "$out/$label.log"
done
