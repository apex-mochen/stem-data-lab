#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ray-hatch"
if [[ "$(cat phase 2>/dev/null)" != ready ]]; then exit 3; fi
parent="$HOME/ray-native-build"
python="$parent/runtime/bin/python"
package="$($python -c 'import pathlib, ray; print(pathlib.Path(ray.__file__).parent)')"
export RAY_DATA_ACTOR_ONLY_BACKEND=1 RAY_DATA_DISABLE_PROGRESS_BARS=1
export RAY_USAGE_STATS_ENABLED=0 RAY_prestart_worker_first_driver=0 PYTHONDONTWRITEBYTECODE=1
trial_set="$1"
shift
mkdir "$trial_set"
trap 'code=$?; printf "%s\n" "$code" > "$trial_set/exit-code"' EXIT
for tag in "$@"; do
    variant="${tag##*-}"
    if [[ "$variant" == base ]]; then
        commit=76348cd6db5ce7df59ead42c8e6cb852c8fdc204
    else
        test "$variant" = candidate
        commit=48ba7c4436dd0b9e5625a0c5c2a5f34a6c9b1eb5
    fi
    src="ray-$commit/python/ray/data"
    cp -a "$src/." "$package/data/"
    export PYTHONPYCACHEPREFIX="$HOME/ray-hatch/pyc-$variant"
    echo "Start $trial_set/$tag"
    timeout 135s "$python" -u replay.py "$parent/input.parquet" "$trial_set/$tag.json" --variant "$variant" ${HATCH_FIXTURE_ARGS:-} > "$trial_set/$tag.log" 2>&1
    echo "Done $trial_set/$tag"
done
