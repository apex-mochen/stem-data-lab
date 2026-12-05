#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: bash run.sh SOURCE_SHARDS PATCHED_RESOURCE_BANK OUTPUT" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
shards=$1
candidate=$2
output=$3
mkdir "$output"
export RAY_DATA_ACTOR_ONLY_BACKEND=1 RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export PYTHONDONTWRITEBYTECODE=1 RAY_USAGE_STATS_ENABLED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module=$("$python" -c 'from ray.data._internal.execution import resource_bank; print(resource_bank.__file__)')
cp "$module" "$output/baseline.py"
baseline_sha=$(sha256sum "$output/baseline.py" | cut -d' ' -f1)
[[ $baseline_sha == 'd9c77ba2965a6c4012b2b863f19f9876c792dfc906c12ba368ab4fd7986285bb' ]]
trap 'cp "$output/baseline.py" "$module"' EXIT

for round in 1 2 3; do
    if [[ $round == 2 ]]; then order=(baseline candidate); else order=(candidate baseline); fi
    for mode in "${order[@]}"; do
        if [[ $mode == candidate ]]; then cp "$candidate" "$module"; else cp "$output/baseline.py" "$module"; fi
        sha=$(sha256sum "$module" | cut -d' ' -f1)
        prefix="$output/matrix-$round-$mode"
        timeout -k 10 190 "$python" -u "$here/paired_replay.py" measure "$mode" "$sha" "$shards" "$prefix" \
            >"$prefix.log" 2>&1
        printf '%s complete\n' "$prefix"
    done
done
"$python" "$here/summarize.py" "$output" > "$output/summary.json"
