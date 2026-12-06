#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ray-native-build"
test "$(cat phase)" = linked
test "$(cat runtime-phase)" = ready
package="$(runtime/bin/python -c 'import pathlib, ray; print(pathlib.Path(ray.__file__).parent)')"
if [ ! -f _raylet-released.so ]; then
    cp "$package/_raylet.so" "$PWD/_raylet-released.so"
fi
install -m 0755 _raylet.so "$package/.raylet-linked.$$"
mv -f "$package/.raylet-linked.$$" "$package/_raylet.so"
sha256sum "$package/_raylet.so"
ldd "$package/_raylet.so"
install -m 0644 actor_pool.py actor_pool_models.py "$package/data/_internal/experimental/execution/operators/"
export RAY_USAGE_STATS_ENABLED=0 RAY_prestart_worker_first_driver=0
runtime/bin/python smoke_linked.py
export RAY_DATA_ACTOR_ONLY_BACKEND=1 RAY_DATA_DISABLE_PROGRESS_BARS=1
runtime/bin/python replay_linked.py input.parquet linked-success.json --mode linked-native
runtime/bin/python replay_linked.py input.parquet linked-timeout.json --mode linked-native --failure
runtime/bin/python bench_linked.py
printf '%s\n' passed > linked-tests-phase
