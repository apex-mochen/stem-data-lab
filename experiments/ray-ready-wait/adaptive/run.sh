#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash adaptive/run.sh SOURCE_SHARDS WIDE_SHARDS OUTPUT" >&2
    exit 2
fi

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
shards=$1
wide=$2
output=$3
mkdir "$output"
module=$("$python" -c 'from ray.data._internal.execution import streaming_executor_state as s; print(s.__file__)')
metrics=$("$python" -c 'from ray.data._internal.execution.interfaces import op_runtime_metrics as m; print(m.__file__)')
cp "$module" "$output/all.py"
cp "$metrics" "$output/base_metrics.py"
trap 'cp "$output/all.py" "$module"; cp "$output/base_metrics.py" "$metrics"' EXIT
patch -s -o "$output/duration.py" "$output/all.py" "$experiment/scheduler.patch"
patch -s -o "$output/duration_metrics.py" "$output/base_metrics.py" "$experiment/worker-metrics.patch"
"$python" "$experiment/../quorum/make_policies.py" "$output/all.py" "$output"
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0 RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for round in 1 2 3; do
    case "$round" in
        1) order=(all half duration); profiles=(short4 skew4 wide phase4);;
        2) order=(half duration all); profiles=(skew4 wide phase4 short4);;
        3) order=(duration all half); profiles=(wide phase4 short4 skew4);;
    esac
    for mode in "${order[@]}"; do
        metrics_source="$output/base_metrics.py"
        if [[ $mode == duration ]]; then
            metrics_source="$output/duration_metrics.py"
        fi
        cp "$output/$mode.py" "$module"
        cp "$metrics_source" "$metrics"
        sum=$(sha256sum "$module" | cut -d ' ' -f 1)
        metrics_sum=$(sha256sum "$metrics" | cut -d ' ' -f 1)
        prefix="$output/$round-$mode"
        "$python" -u "$experiment/replay.py" --variant "$mode" --module-sha256 "$sum" \
            --metrics-sha256 "$metrics_sum" --fixture "$wide" --shards "$shards" \
            --out "$prefix.json" --profiles "${profiles[@]}" >"$prefix.log" 2>&1
        printf '%s complete\n' "$prefix"
    done
done
"$python" "$experiment/summarize.py" "$output" "$output/report.json"
