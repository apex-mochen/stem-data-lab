#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash single-pass/run.sh SOURCE_SHARDS WIDE_SHARDS OUTPUT" >&2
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
cp "$metrics" "$output/all_metrics.py"
trap 'cp "$output/all.py" "$module"; cp "$output/all_metrics.py" "$metrics"' EXIT
patch -s -o "$output/duration.py" "$output/all.py" "$experiment/../adaptive/scheduler.patch"
patch -s -o "$output/duration_metrics.py" "$output/all_metrics.py" "$experiment/../adaptive/worker-metrics.patch"
patch -s -o "$output/lazy.py" "$output/duration.py" "$experiment/../lazy/scheduler.patch"
patch -s -o "$output/lazy_metrics.py" "$output/duration_metrics.py" "$experiment/../lazy/worker-metrics.patch"
patch -s -o "$output/gate.py" "$output/lazy.py" "$experiment/scheduler.patch"
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0 RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

for round in 1 2 3; do
    case "$round" in
        1) order=(all lazy gate); profiles=(short4 skew4 wide phase4);;
        2) order=(lazy gate all); profiles=(skew4 wide phase4 short4);;
        3) order=(gate all lazy); profiles=(wide phase4 short4 skew4);;
    esac
    for mode in "${order[@]}"; do
        cp "$output/$mode.py" "$module"
        metrics_source="$output/lazy_metrics.py"
        if [[ $mode == all ]]; then
            metrics_source="$output/all_metrics.py"
        fi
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
