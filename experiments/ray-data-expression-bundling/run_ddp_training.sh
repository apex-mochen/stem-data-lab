#!/usr/bin/env bash
set -euo pipefail
experiment=$(cd "$(dirname "$0")" && pwd)
artifacts=$1
fixture=$2
checkout=$3
revision=$4
shift 4
work=$(mktemp -d)
mkdir -p "$artifacts" "$work/review"
python -m pip install 'torch==2.11.0+cpu' \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
ray_path=$(python -c 'from pathlib import Path; import ray; print(Path(ray.__file__).resolve().parent)')
cp -a "$ray_path" "$work/review/"
python "$experiment/prepare_split_probe.py" "$work/review" "$checkout" "$work/probe"
cp "$work/probe/"*.patch "$work/probe/probe.json" "$artifacts/"
export GLOO_SOCKET_IFNAME=lo
export RAY_TMPDIR="$work"
mkdir -p "$RAY_TMPDIR/ray"
export PYTHONPATH="$work/probe${PYTHONPATH:+:$PYTHONPATH}"
python -u "$experiment/check_ddp_training_split.py" "$fixture" "$work/epoch" \
  --ray-commit "$revision" --contexts 64 256 --rows 4096 "$@" \
  2>&1 | tee "$artifacts/epochs.log"
cp "$work/epoch/results.json" "$artifacts/epochs.json"
