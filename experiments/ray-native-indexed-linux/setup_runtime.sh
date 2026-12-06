#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/ray-native-build"
wheel=ray-3.0.0.dev0-cp312-cp312-manylinux2014_x86_64.whl
python3 -m venv runtime
runtime/bin/python -m pip install --disable-pip-version-check "./${wheel}[data]" 'pyarrow==26.0.1'
runtime/bin/python -c 'import ray, pyarrow; print(ray.__commit__, pyarrow.__version__)'
printf '%s\n' ready > runtime-phase
