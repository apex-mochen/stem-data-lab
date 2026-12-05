#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: bash run_matrix.sh SOURCE_SHARDS WIDE_SHARDS OUTPUT" >&2
    exit 2
fi

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
source_shards=$1
wide_shards=$2
output=$3
mkdir "$output"
module=$("$python" -c 'from ray.data._internal.execution import streaming_executor_state as s; print(s.__file__)')
cp "$module" "$output/all.py"
trap 'cp "$output/all.py" "$module"' EXIT
patch -s -o "$output/any.py" "$output/all.py" "$experiment/wait-any.patch"
patch -s -o "$output/collect.py" "$output/all.py" "$experiment/wait-collect.patch"
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0 RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for round in 1 2 3; do
    case "$round" in
        1) order=(all any collect); profiles=(short wide);;
        2) order=(any collect all); profiles=(wide short);;
        3) order=(collect all any); profiles=(short wide);;
    esac
    for mode in "${order[@]}"; do
        cp "$output/$mode.py" "$module"
        sum=$(sha256sum "$module" | cut -d ' ' -f 1)
        prefix="$output/$round-$mode"
        "$python" -u "$experiment/linux_replay.py" --variant "$mode" --module-sha256 "$sum" \
            --fixture "$wide_shards" --shards "$source_shards" \
            --out "$prefix.json" --profiles "${profiles[@]}" >"$prefix.log" 2>&1
        printf '%s complete\n' "$prefix"
    done
done

"$python" "$experiment/summarize.py" "$output" "$output/report.json"
