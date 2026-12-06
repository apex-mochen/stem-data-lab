#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ray-native-build"
if [ "$(cat phase)" = linked ]; then
    echo 'The original build already linked'
    exit 0
fi
parent="$(cat build.pid)"
client="$(pgrep -P "$parent" -x bazel-linux || true)"
if [ -n "$client" ]; then
    test "$(ps -p "$client" -o ppid= | tr -d ' ')" = "$parent"
    kill -INT "$client"
fi
for _ in $(seq 1 40); do
    if ! ps -p "$parent" -o stat= | grep -qv '^Z'; then break; fi
    sleep 1
done
if ps -p "$parent" -o stat= | grep -qv '^Z'; then
    echo 'The previous build has not exited'
    exit 1
fi
test "$(cat phase)" != linked
python3 - <<'PY'
from pathlib import Path
file = Path("checkout/bazel/rocksdb.BUILD")
before = file.read_text()
anchor = '    generate_args = ["-G", "Unix Makefiles"],\n'
assert before.count(anchor) == 1
assert 'build_args = ["--parallel", "4"]' not in before
file.write_text(before.replace(anchor, anchor + '    build_args = ["--parallel", "4"],\n'))
PY
cp build.log build-serial-rocksdb.log
mv bazel-exit bazel-serial-exit
printf '%s\n' bazel-started > phase
root="$PWD"
export PYTHON3_BIN_PATH=/usr/bin/python3 HERMETIC_PYTHON_VERSION=3.12
cd checkout
set +e
"$root/bazel-linux" --output_user_root="$root/bazel-root" build --jobs=3     --local_resources=memory=7600 --color=no --show_progress_rate_limit=10     //:raylet_so_files
status=$?
set -e
printf "%s\n" "$status" > "$root/bazel-exit"
if [ "$status" -ne 0 ]; then
    printf "%s\n" bazel-failed > "$root/phase"
    exit "$status"
fi
test -s bazel-bin/python/ray/_raylet.so
cp -L bazel-bin/python/ray/_raylet.so "$root/_raylet.so"
sha256sum "$root/_raylet.so" > "$root/linked-sha256"
printf "%s\n" linked > "$root/phase"
