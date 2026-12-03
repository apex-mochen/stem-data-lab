#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd "$(dirname "$0")" && pwd)
artifacts=$1
fixture=$2
checkout=$3
revision=$4
wheel=$(realpath "$5")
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
ARG BASE_IMAGE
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
run_node() {
    docker run --detach --init --network "$network" --hostname "$1" --cpus 2 --shm-size 512m \
        --env PYTHONPATH=/probe:/experiment --env RAY_USAGE_STATS_ENABLED=0 \
        --env PYTHONUTF8=1 --env PYTHONDONTWRITEBYTECODE=1 \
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

for round in 0 1 2; do
    for condition in plain hints; do
        name="$condition-$round"
        hints=()
        if [[ "$condition" == hints ]]; then hints=(--locality-hints); fi
        network_sample > "$artifacts/$name-net-before.txt"
        docker exec "$head" python -u /experiment/check_streaming_split.py /replay/cc-news.parquet "/replay/$name" \
            --address "$head_ip:6379" --nodes 2 --ranks 4 --rows 4096 --slow-ms 80 \
            --ray-commit "$revision" --round "$round" "${hints[@]}" \
            2>&1 | tee "$artifacts/$name.log"
        network_sample > "$artifacts/$name-net-after.txt"
        cp "$work/data/$name/results.json" "$artifacts/$name.json"
    done
done
