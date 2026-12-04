"""Freeze and collect a disjoint GSM8K refill for the ADE fixed-budget replay."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def collect(args):
    sys.path[:0] = [str(args.stem / "experiments/ade-trajectory-selection"), str(args.stem)]
    from collect import local_server, MODEL_ID, MODEL_SHA256
    from calculator_ablation import SPLITS, exclude_overlap, read_split
    from rollout_trajectory import run_case

    train, test = (read_split(args.data, split) for split in ("train", "test"))
    base_path = args.stem / "experiments/ade-trajectory-selection/train-rollouts.jsonl"
    raw = base_path.read_bytes().replace(b"\r\n", b"\n")
    prior = [json.loads(line) for line in raw.splitlines()]
    assert sha(raw) == "552856c4d49e731502062a78bb574da7db3471b34b1a1b0c9bceee747ad22ab5"
    prior_ordinals = {row["source_row"] for row in prior}
    assert all(train[row["source_row"]]["question"] == row["question"] for row in prior)
    clean, excluded = exclude_overlap(train, test)
    disjoint, copies = exclude_overlap(clean, prior)
    eligible = {row["question"] for row in disjoint}
    slots = [i for i, row in enumerate(train) if i not in prior_ordinals and row["question"] in eligible]
    sampled = random.Random(args.seed).sample(slots, args.count)
    assert len({train[i]["question"] for i in sampled}) == len(sampled)
    args.output.mkdir(parents=True)
    manifest = {"splits_sha256": SPLITS, "old_rollouts_sha256": sha(raw), "model": MODEL_ID,
                "model_sha256": MODEL_SHA256, "seed": args.seed, "threads": args.threads,
                "source_rows": sampled, "excluded_against_test": excluded, "excluded_against_old_train": copies}
    fixed = (json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
    (args.output / "refill-source.json").write_bytes(fixed)
    start = time.perf_counter()
    with local_server(args) as (endpoint, engine):
        with (args.output / "refill-rollouts.jsonl").open("w",encoding="utf-8",newline="\n") as stream:
            for count, ordinal in enumerate(sampled,1):
                case = run_case(train[ordinal], ordinal, endpoint, MODEL_ID, args.seed)
                case["id"] = f"gsm8k-train:{ordinal}"
                stream.write(json.dumps(case,ensure_ascii=False)+"\n")
                stream.flush()
                print(count,case["id"],case["correct"],flush=True)
    rollout = (args.output / "refill-rollouts.jsonl").read_bytes()
    observations = [json.loads(line) for line in rollout.splitlines()]
    report = {**manifest,"engine_version":engine,"source_manifest_sha256":sha(fixed),"rollouts_sha256":sha(rollout),
              "with_final":sum(row["final"] is not None for row in observations),
              "with_calculator":sum(any(step.get("observed") is not None for step in row["steps"]) for row in observations),
              "correct_finals":sum(row["correct"] for row in observations),"seconds":time.perf_counter()-start}
    (args.output / "refill-collection.json").write_bytes((json.dumps(report,indent=2,sort_keys=True)+'\n').encode())


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('stem','data','output','engine','model'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--seed',type=int,default=1427)
    parser.add_argument('--count',type=int,default=96)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--port',type=int,default=18417)
    collect(parser.parse_args())
