#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ray-native-build"
printf '%s\n' "preparing" > phase
if ! command -v g++ >/dev/null || ! command -v git >/dev/null || ! command -v unzip >/dev/null || ! test -f /usr/include/python3.12/Python.h; then
    sudo -n apt-get update
    sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential python3-dev python3-venv unzip zip git curl pkg-config
fi
command -v g++
python3 --version
date --iso-8601=seconds
if [ ! -d checkout ]; then
    mkdir checkout
    tar -xzf source.tar.gz -C checkout --strip-components=1
fi
if ! git -C checkout apply --reverse --check "$PWD/native-actor-info.patch" >/dev/null 2>&1; then
    git -C checkout apply --check "$PWD/native-actor-info.patch"
    git -C checkout apply "$PWD/native-actor-info.patch"
fi
chmod +x bazel-linux
./bazel-linux --version
cp -f /etc/os-release guest-os-release
printf '%s\n' "bazel-started" > phase
root="$PWD"
export PYTHON3_BIN_PATH=/usr/bin/python3
export HERMETIC_PYTHON_VERSION=3.12
cd checkout
set +e
"$root/bazel-linux" --output_user_root="$root/bazel-root" build --jobs=4     --local_resources=memory=7600 --color=no --show_progress_rate_limit=10     //:raylet_so_files
status=$?
set -e
printf "%s\n" "$status" > "$root/bazel-exit"
if [ "$status" -ne 0 ]; then
    printf "%s\n" "bazel-failed" > "$root/phase"
    exit "$status"
fi
test -s bazel-bin/python/ray/_raylet.so
cp -L bazel-bin/python/ray/_raylet.so "$root/_raylet.so"
sha256sum "$root/_raylet.so" > "$root/linked-sha256"
printf "%s\n" "linked" > "$root/phase"
