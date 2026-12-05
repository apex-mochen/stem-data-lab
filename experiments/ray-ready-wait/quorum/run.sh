#!/usr/bin/env bash
set -euo pipefail
skew=false
if [[ ${1:-} == --skew ]]; then
    skew=true
    shift
fi
if [[ $# != 3 ]]; then
    echo "Usage: bash quorum/run.sh [--skew] SOURCE_SHARDS WIDE_SHARDS OUTPUT" >&2
    exit 2
fi
candidates=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
source_shards=$1
wide_shards=$2
output=$3
mkdir "$output"
module=$("$python" -c 'from ray.data._internal.execution import streaming_executor_state as s; print(s.__file__)')
cp "$module" "$output/all.py"
trap 'cp "$output/all.py" "$module"' EXIT
patch -s -o "$output/any.py" "$output/all.py" "$candidates/../wait-any.patch"
"$python" "$candidates/make_policies.py" "$output/all.py" "$output"
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0 RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for round in 1 2 3; do
    if "$skew"; then
        profiles=(skew4)
        case "$round" in
            1) order=(all any half);;
            2) order=(half all any);;
            3) order=(any half all);;
        esac
    else
        case "$round" in
            1) order=(all tail half any); profiles=(short4 short6 wide);;
            2) order=(half any all tail); profiles=(wide short4 short6);;
            3) order=(tail all any half); profiles=(short6 wide short4);;
        esac
    fi
    for mode in "${order[@]}"; do
        cp "$output/$mode.py" "$module"
        sum=$(sha256sum "$module" | cut -d ' ' -f 1)
        prefix="$output/$round-$mode"
        "$python" -u "$candidates/../linux_replay.py" --variant "$mode" --module-sha256 "$sum" \
            --fixture "$wide_shards" --shards "$source_shards" \
            --out "$prefix.json" --profiles "${profiles[@]}" >"$prefix.log" 2>&1
        printf '%s complete\n' "$prefix"
    done
done
summary_args=()
if "$skew"; then
    summary_args+=(--skew)
fi
"$python" "$candidates/summarize.py" "$output" "$output/report.json" "${summary_args[@]}"
