#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash run.sh EIGHT_SOURCE_SHARDS OUTPUT" >&2
    exit 2
fi

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
source=$1
output=$2
mkdir -p "$output/matrix"
module=$("$python" -c 'from ray.data._internal.execution import streaming_executor_state as s; print(s.__file__)')
metrics=$("$python" -c 'from ray.data._internal.execution.interfaces import op_runtime_metrics as m; print(m.__file__)')
cp "$module" "$output/all.py"
cp "$metrics" "$output/all_metrics.py"
trap 'cp "$output/all.py" "$module"; cp "$output/all_metrics.py" "$metrics"' EXIT

"$python" "$experiment/../quorum/make_policies.py" "$output/all.py" "$output"
patch -s -o "$output/duration.py" "$output/all.py" "$experiment/../adaptive/scheduler.patch"
patch -s -o "$output/duration_metrics.py" "$output/all_metrics.py" "$experiment/../adaptive/worker-metrics.patch"
patch -s -o "$output/lazy.py" "$output/duration.py" "$experiment/../lazy/scheduler.patch"
patch -s -o "$output/lazy_metrics.py" "$output/duration_metrics.py" "$experiment/../lazy/worker-metrics.patch"
patch -s -o "$output/gate.py" "$output/lazy.py" "$experiment/../single-pass/scheduler.patch"

export PYTHONPATH="$experiment/../single-pass${PYTHONPATH:+:$PYTHONPATH}"
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_ACTOR_ONLY_BACKEND=0 RAY_DATA_METADATA_PREFETCH_ON_THREAD=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$python" "$experiment/clean_replay.py" prepare "$source" "$output/fixture"

for round in 1 2 3; do
    case "$round" in
        1) order=(base gate half); profiles=(streaming staged);;
        2) order=(gate half base); profiles=(staged streaming);;
        3) order=(half base gate); profiles=(streaming staged);;
    esac
    for mode in "${order[@]}"; do
        case "$mode" in
            base) scheduler="$output/all.py"; stats="$output/all_metrics.py";;
            gate) scheduler="$output/gate.py"; stats="$output/lazy_metrics.py";;
            half) scheduler="$output/half.py"; stats="$output/all_metrics.py";;
        esac
        cp "$scheduler" "$module"
        cp "$stats" "$metrics"
        prefix="$output/matrix/$round-$mode"
        timeout -k 10 225 "$python" -u "$experiment/clean_replay.py" run "$output/fixture" "$prefix.json" \
            --mode "$mode" --scheduler-sha256 "$(sha256sum "$module" | cut -d' ' -f1)" \
            --metrics-sha256 "$(sha256sum "$metrics" | cut -d' ' -f1)" \
            --profiles "${profiles[@]}" >"$prefix.log" 2>&1
        printf '%s complete\n' "$prefix"
    done
done
