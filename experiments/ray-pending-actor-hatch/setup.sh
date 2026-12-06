#!/usr/bin/env bash
set -euo pipefail
work="$HOME/ray-hatch"
mkdir -p "$work"
cd "$work"
for commit in 76348cd6db5ce7df59ead42c8e6cb852c8fdc204 48ba7c4436dd0b9e5625a0c5c2a5f34a6c9b1eb5; do
    curl --location --fail --retry 2 --max-time 100 --silent --show-error "https://codeload.github.com/ray-project/ray/tar.gz/$commit" -o "$commit.tgz"
    tar xzf "$commit.tgz" "ray-$commit/python/ray/data"
    sha256sum "$commit.tgz"
done
parent="$HOME/ray-native-build"
python="$parent/runtime/bin/python"
package="$($python -c 'import pathlib, ray; print(pathlib.Path(ray.__file__).parent)')"
install -m 0755 "$parent/_raylet-released.so" "$package/.raylet-stock.new"
mv "$package/.raylet-stock.new" "$package/_raylet.so"
sha256sum "$package/_raylet.so"
printf 'ready\n' > phase
