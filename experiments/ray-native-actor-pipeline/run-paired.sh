#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ray-native-build"
export RAY_DATA_ACTOR_ONLY_BACKEND=1 RAY_DATA_DISABLE_PROGRESS_BARS=1
export RAY_USAGE_STATS_ENABLED=0 RAY_prestart_worker_first_driver=0
mkdir pairs
trap 'code=$?; printf "%s\n" "$code" > pairs/exit-code' EXIT
for round in 1 2 3; do
    for inventory in 0 2048; do
        methods=(scan indexed)
        if [[ "$round" = 2 ]]; then methods=(indexed scan); fi
        for method in "${methods[@]}"; do
            tag="${round}-${inventory}-${method}"
            echo "Starting $tag"
            timeout 105s runtime/bin/python -u paired.py input.parquet "pairs/$tag.json" --mode "$method" --inventory "$inventory" > "pairs/$tag.log" 2>&1
            echo "Completed $tag"
        done
    done
done
