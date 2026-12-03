#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd "$(dirname "$0")" && pwd)
artifacts=$1
fixture=$2
checkout=$3
revision=$4
wheel=$(realpath "$5")

# Measure the first expression bundle on the held-out four-rank workload.
profile="${RAY_SPLIT_PROFILE:-ddp-holdout}"
if [[ "$profile" == ddp-holdout ]]; then
    holdout="$artifacts/ddp-holdout"
    mkdir -p "$holdout"
    python "$experiment/select_ccnews_holdout.py" "$fixture" "$holdout/holdout.parquet" "$holdout/selection.json"
    bash "$experiment/run_ddp_training.sh" "$holdout" "$holdout/holdout.parquet" "$checkout" "$revision" --rounds 3 --preserve-bundle-kib 2048 --first-bundle-kib 256 --ranks 4 --batch-rows 16
    rm -f -- "$holdout/holdout.parquet"
    exit 0
fi
if [[ "$profile" == ddp-sweep ]]; then
    bash "$experiment/run_ddp_training.sh" "$artifacts/ddp-sweep" "$fixture" "$checkout" "$revision" --rounds 4 --preserve-bundle-kib 128 512 2048
    exit 0
fi

# Run the optimizer-epoch comparison before the split-only regression replay.
ddp_artifacts="$artifacts/ddp"
mkdir -p "$ddp_artifacts"
printf 'Running full PyTorch DDP epochs before the split regression\n'
bash "$experiment/run_ddp_training.sh" "$ddp_artifacts" "$fixture" "$checkout" "$revision"

work=$(mktemp -d)
tag="ray-split-validation-$(basename "$work" | tr '[:upper:]._ ' '[:lower:]---')"
network="$tag"
head=
worker=

cleanup() {
    local node
    for node in "$head" "$worker"; do
        if [[ -n "$node" ]]; then
            docker rm --force "$node" >/dev/null || true
        fi
    done
    docker network rm "$network" >/dev/null 2>&1 || true
    rm -f -- "$work/auth-token"
}
trap cleanup EXIT

mkdir -p "$artifacts" "$work/image" "$work/review-runtime" "$work/data"
cp "$fixture" "$work/data/cc-news.parquet"
ray_path=$(python -c 'from pathlib import Path; import ray; print(Path(ray.__file__).resolve().parent)')
cp -a "$ray_path" "$work/review-runtime/"
python "$experiment/prepare_split_probe.py" "$work/review-runtime" "$checkout" "$work/probe"
cp "$work/probe/"*.patch "$work/probe/probe.json" "$artifacts/"
cp "$wheel" "$work/image/"

cat > "$work/image/Dockerfile" <<'EOF'
ARG BASE_IMAGE=python:3.12-slim-bookworm
FROM $BASE_IMAGE
COPY *.whl /tmp/wheels/
RUN python -m pip install --no-cache-dir /tmp/wheels/*.whl pyarrow==26.0.1 pandas==2.3.3 fsspec==2026.2.0 aiohttp==3.14.5
EOF
docker pull python:3.12-slim-bookworm
base_image=$(docker image inspect python:3.12-slim-bookworm --format '{{index .RepoDigests 0}}')
docker build --build-arg "BASE_IMAGE=$base_image" --tag "$tag" "$work/image"
docker image inspect "$tag" --format '{{.Id}}' > "$artifacts/runtime-image.txt"
printf '%s\n' "$base_image" >> "$artifacts/runtime-image.txt"

# Keep both Ray nodes on a dedicated network with no published ports.
docker network create --internal "$network"
(umask 077; python -c 'import secrets; print(secrets.token_hex(32))' > "$work/auth-token")
run_node() {
    docker run --detach --init --network "$network" --hostname "$1" --cpus 2 --shm-size 512m \
        --env PYTHONPATH=/probe:/experiment --env RAY_USAGE_STATS_ENABLED=0 \
        --env PYTHONUTF8=1 --env PYTHONDONTWRITEBYTECODE=1 \
        --env RAY_AUTH_MODE=token --env RAY_AUTH_TOKEN_PATH=/run/ray-auth-token \
        --mount "type=bind,source=$work/auth-token,target=/run/ray-auth-token,readonly" \
        --mount "type=bind,source=$work/probe,target=/probe,readonly" \
        --mount "type=bind,source=$experiment,target=/experiment,readonly" \
        --mount "type=bind,source=$work/data,target=/replay" \
        "$tag" sleep infinity
}
node_ip() {
    docker inspect --format '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$1"
}
head=$(run_node ray-split-head)
worker=$(run_node ray-split-worker)
head_ip=$(node_ip "$head")
worker_ip=$(node_ip "$worker")
[[ -n "$head_ip" && -n "$worker_ip" && "$head_ip" != "$worker_ip" ]]
options=(--num-cpus=2 --object-store-memory=134217728 --disable-usage-stats)
docker exec "$head" ray start --head --node-ip-address="$head_ip" --port=6379 --include-dashboard=false "${options[@]}"
docker exec "$worker" ray start --address="$head_ip:6379" --node-ip-address="$worker_ip" "${options[@]}"
docker exec "$head" python -c 'import platform, ray; print(platform.python_version(), ray.__commit__)' >> "$artifacts/runtime-image.txt"

network_sample() {
    local node
    for node in "$head" "$worker"; do
        docker exec "$node" sh -c 'printf "%s " "$(hostname)"; paste -sd " " /sys/class/net/eth0/statistics/rx_bytes /sys/class/net/eth0/statistics/tx_bytes'
    done
}

run_trial() {
    local name=$1 round=$2
    shift 2
    network_sample > "$artifacts/$name-net-before.txt"
    docker exec "$head" python -u /experiment/check_streaming_split.py /replay/cc-news.parquet "/replay/$name" \
        --address "$head_ip:6379" --nodes 2 --ranks 4 --rows 4096 --slow-ms 80 \
        --ray-commit "$revision" --round "$round" "$@" \
        2>&1 | tee "$artifacts/$name.log"
    network_sample > "$artifacts/$name-net-after.txt"
    cp "$work/data/$name/results.json" "$artifacts/$name.json"
}

for round in 0 1 2; do
    run_trial "plain-$round" "$round"
    run_trial "hints-$round" "$round" --locality-hints --unordered
done
run_trial hints-lossless 0 --locality-hints --unordered --lossless
