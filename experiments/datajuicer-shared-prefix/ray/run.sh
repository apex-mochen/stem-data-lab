#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash run.sh NATURAL_PARQUET OUTPUT" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python}
source=$1
output=$2
mkdir "$output"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0 HF_HUB_OFFLINE=1

measure() {
    local label=$1 mode=$2 replay_case=${3:-normal}
    "$python" -u "$here/branch_probe.py" "$source" "$output/$label" "$mode" --case "$replay_case" \
        >"$output/$label.log" 2>&1
    grep '^{' "$output/$label.log" | tail -1
}

{
    measure local-serial thread-serial
    measure local-parallel thread
    for round in 1 2 3; do
        case "$round" in
            1) modes=(independent-ray ray-common ray-driver);;
            2) modes=(ray-driver independent-ray ray-common);;
            3) modes=(ray-common ray-driver independent-ray);;
        esac
        for mode in "${modes[@]}"; do
            measure "$round-$mode" "$mode"
        done
    done
    measure skip-export ray-common skip-export
    measure failure-fast ray-common failure-fast
    measure failure-continue ray-common failure-continue
} >"$output/receipts.jsonl"

"$python" -c 'import json, sys; print(json.dumps([json.loads(line) for line in sys.stdin], indent=2))' \
    < "$output/receipts.jsonl" > "$output/receipts.json"
"$python" "$here/summarize.py" "$output/receipts.json" >"$output/report.json"
"$python" "$here/check_payload.py" "$source" >"$output/payload-check.log" 2>&1
