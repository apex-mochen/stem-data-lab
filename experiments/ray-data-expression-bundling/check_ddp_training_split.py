"""Benchmark a PyTorch DDP epoch reading Ray Data streaming splits."""

import argparse
import hashlib
import json
import math
from datetime import timedelta
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import ray
import torch
import torch.distributed as dist
from check_streaming_split import build_splits, setup_cluster, summarize
from prepare_split_probe import RULE
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from replay import prepare_inputs
from torch import nn
from torch.nn.parallel import DistributedDataParallel

MODES = ("review", "coalesce", "preserve")
RAY_NODES = 2
SEED = 173


class ByteDecoder(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)
        self.positions = nn.Embedding(context, 32)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(32, 4, 96, dropout=0, batch_first=True),
            1,
            enable_nested_tensor=False,
        )
        self.output = nn.Linear(32, 256)
        self.register_buffer(
            "causal_mask", torch.ones((context, context), dtype=torch.bool).triu(1)
        )

    def forward(self, tokens):
        hidden = self.embedding(tokens) + self.positions(torch.arange(tokens.size(1)))
        return self.output(self.encoder(hidden, mask=self.causal_mask))


def weights_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode() + b"\0")
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def encode(texts, context):
    width = context + 1
    data = [text.encode("utf8")[:width] for text in texts]
    if any(len(text) != width for text in data):
        raise ValueError("the filter must retain a full byte prefix for each document")
    return b"".join(data)


@ray.remote(num_cpus=1)
class Trainer:
    def __init__(self, rank):
        self.rank = rank
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)

    def open(self, port, world_size):
        timeout = timedelta(seconds=45)
        store = dist.TCPStore(
            "127.0.0.1", port, is_master=False, timeout=timeout, use_libuv=False
        )
        dist.init_process_group(
            "gloo", store=store, rank=self.rank, world_size=world_size, timeout=timeout
        )
        return ray.get_runtime_context().get_node_id()

    def reset(self, context):
        self.context = context
        torch.manual_seed(SEED)
        self.model = DistributedDataParallel(
            ByteDecoder(context), broadcast_buffers=False
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=0.002, foreach=False
        )
        return self.weights()

    def train(self, split, batch_rows):
        waits, update_times, ids = [], [], []
        started = perf_counter()
        first_batch = None
        tokens_sha = hashlib.sha256()
        loss_sha = hashlib.sha256()
        batches = iter(
            split.iter_batches(
                batch_size=batch_rows, batch_format="pyarrow", prefetch_batches=1
            )
        )
        try:
            while True:
                request = perf_counter()
                batch = next(batches, None)
                available = perf_counter()
                if batch is None:
                    break
                if first_batch is None:
                    first_batch = available - started
                waits.append(available - request)
                ids.extend(batch["row_id"].to_pylist())
                data = encode(batch["text"].to_pylist(), self.context)
                tokens_sha.update(data)
                tokens = (
                    torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())
                    .long()
                    .view(len(batch), self.context + 1)
                )
                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(tokens[:, :-1])
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, 256), tokens[:, 1:].reshape(-1)
                )
                loss.backward()
                self.optimizer.step()
                loss_sha.update(float(loss.detach()).hex().encode() + b"\n")
                update_times.append(perf_counter() - available)
        finally:
            batches.close()
        return {
            "rank": self.rank,
            "ids": ids,
            "token_sha256": tokens_sha.hexdigest(),
            "loss_sha256": loss_sha.hexdigest(),
            "steps": len(update_times),
            "targets": len(ids) * self.context,
            "first_batch_seconds": first_batch,
            "input_wait_seconds": sum(waits),
            "input_wait_p95_seconds": sorted(waits)[math.ceil(0.95 * len(waits)) - 1],
            "training_seconds": sum(update_times),
        }

    def weights(self):
        return weights_digest(self.model.module)

    def close(self):
        dist.destroy_process_group()


def verify_ranks(ranks, reference, context, batch_rows):
    all_ids = [value for rank in ranks for value in rank["ids"]]
    world_size = len(ranks)
    retained = len(reference) - len(reference) % world_size
    if len(all_ids) != retained or len(set(all_ids)) != retained:
        raise ValueError("the epoch must consume the expected distinct examples")
    for rank in ranks:
        ids = rank.pop("ids")
        if len(ids) != retained // world_size or rank["steps"] != math.ceil(
            len(ids) / batch_rows
        ):
            raise ValueError("rank counts or optimizer steps diverged")
        if (
            rank["token_sha256"]
            != hashlib.sha256(encode([reference[i] for i in ids], context)).hexdigest()
        ):
            raise ValueError(
                "trained bytes differ from the independent Arrow reference"
            )
        rank["row_ids_sha256"] = hashlib.sha256(
            np.asarray(ids, dtype="<i8").tobytes()
        ).hexdigest()
        rank["rows"] = len(ids)
    return sorted(reference.keys() - set(all_ids))


def execute(
    inputs,
    reference,
    trainers,
    mode,
    bundle_bytes,
    first_bundle_bytes,
    context,
    batch_rows,
):
    initial = ray.get([worker.reset.remote(context) for worker in trainers], timeout=90)
    if len(set(initial)) != 1:
        raise ValueError("initial rank weights differ")
    started = perf_counter()
    splits = build_splits(
        inputs,
        equal=True,
        mode=mode,
        ranks=len(trainers),
        bundle_bytes=bundle_bytes,
        first_bundle_bytes=first_bundle_bytes,
    )
    coordinator = splits[0]._coord_actor
    try:
        ranks = ray.get(
            [
                worker.train.remote(split, batch_rows)
                for worker, split in zip(trainers, splits, strict=True)
            ],
            timeout=180,
        )
        seconds = perf_counter() - started
        stats = ray.get(coordinator.stats.remote(), timeout=15)
    finally:
        ray.kill(coordinator)
    final = ray.get([worker.weights.remote() for worker in trainers], timeout=15)
    if len(set(final)) != 1 or final[0] == initial[0]:
        raise ValueError("DDP did not apply the same optimizer updates on all ranks")
    omitted = verify_ranks(ranks, reference, context, batch_rows)
    (expression,) = [
        stage for stage in summarize(stats) if stage["operator"].startswith("Filter(")
    ]
    return {
        "target_bundle_bytes": bundle_bytes if mode != "review" else None,
        "first_bundle_bytes": first_bundle_bytes,
        "context": context,
        "seconds": seconds,
        "targets_per_second": sum(rank["targets"] for rank in ranks) / seconds,
        "initial_weights_sha256": initial[0],
        "final_weights_sha256": final[0],
        "ranks": ranks,
        "omitted_row_ids": omitted,
        "expression_tasks": expression["tasks"],
        "expression_output_blocks": expression["output_blocks"],
        "spilled_bytes": stats.to_summary().dataset_bytes_spilled,
    }


def summarize_epochs(trials, policies):
    groups = {}
    for trial in trials:
        arm = groups.setdefault(trial["context"], {}).setdefault(trial["round"], {})
        if trial["mode"] in arm:
            raise ValueError("a policy was recorded twice")
        arm[trial["mode"]] = trial

    def rank_hashes(trial, fields):
        return [tuple(rank[field] for field in fields) for rank in trial["ranks"]]

    result = {}
    for context, rounds in groups.items():
        arms = list(rounds.values())
        if any(set(arm) != set(policies) for arm in arms):
            raise ValueError("each round must cover all configured policies")
        if (
            len(
                {
                    trial["initial_weights_sha256"]
                    for arm in arms
                    for trial in arm.values()
                }
            )
            != 1
        ):
            raise ValueError("training conditions started from different models")
        result[str(context)] = {
            mode: {
                "median_epoch_seconds": median(arm[mode]["seconds"] for arm in arms),
                "median_targets_per_second": median(
                    arm[mode]["targets_per_second"] for arm in arms
                ),
                "median_slowest_rank_first_batch_seconds": median(
                    max(rank["first_batch_seconds"] for rank in arm[mode]["ranks"])
                    for arm in arms
                ),
                "median_slowest_rank_input_wait_seconds": median(
                    max(rank["input_wait_seconds"] for rank in arm[mode]["ranks"])
                    for arm in arms
                ),
                "median_slowest_rank_training_seconds": median(
                    max(rank["training_seconds"] for rank in arm[mode]["ranks"])
                    for arm in arms
                ),
                "faster_pairs_than_review": sum(
                    arm[mode]["seconds"] < arm["review"]["seconds"] for arm in arms
                ),
                "matching_review_rank_inputs": sum(
                    rank_hashes(arm[mode], ("row_ids_sha256", "token_sha256", "steps"))
                    == rank_hashes(
                        arm["review"], ("row_ids_sha256", "token_sha256", "steps")
                    )
                    for arm in arms
                ),
                "matching_review_final_states": sum(
                    arm[mode]["final_weights_sha256"]
                    == arm["review"]["final_weights_sha256"]
                    for arm in arms
                ),
                "matching_review_rank_losses": sum(
                    rank_hashes(arm[mode], ("loss_sha256",))
                    == rank_hashes(arm["review"], ("loss_sha256",))
                    for arm in arms
                ),
            }
            for mode in policies
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ray-commit", required=True)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--contexts", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--ranks", type=int, choices=(2, 4), default=2)
    parser.add_argument("--batch-rows", type=int, default=32)
    parser.add_argument(
        "--preserve-bundle-kib",
        type=int,
        nargs="+",
        metavar="KIB",
        help="compare the staged policy with these block-preserving bundle targets",
    )
    parser.add_argument(
        "--first-bundle-kib",
        type=int,
        help="also test a smaller first block-preserving bundle",
    )
    args = parser.parse_args()
    target_kib = args.preserve_bundle_kib
    if target_kib is None:
        policy_settings = {mode: (mode, 512 << 10, None) for mode in MODES}
    else:
        if min(target_kib) <= 0 or len(set(target_kib)) != len(target_kib):
            parser.error("bundle targets must be positive and distinct")
        policy_settings = {"review": ("review", 512 << 10, None)}
        policy_settings.update(
            {f"preserve-{kib}kib": ("preserve", kib << 10, None) for kib in target_kib}
        )
    first_kib = args.first_bundle_kib
    if first_kib is not None:
        if target_kib is None or not 0 < first_kib < min(target_kib):
            parser.error(
                "the first bundle must be positive and smaller than each steady target"
            )
        policy_settings.update(
            {
                f"preserve-{kib}kib-first-{first_kib}kib": (
                    "preserve",
                    kib << 10,
                    first_kib << 10,
                )
                for kib in target_kib
            }
        )
    policies = tuple(policy_settings)
    if ray.__commit__ != args.ray_commit or not dist.is_gloo_available():
        parser.error("the expected Ray revision and PyTorch Gloo backend are required")
    if (
        min(args.rows, args.rounds, args.batch_rows, *args.contexts) <= 0
        or max(args.contexts) >= 1000
    ):
        parser.error(
            "sizes must be positive and contexts must fit the shortest retained document"
        )
    runtime = Path(ray.__file__).resolve().parent
    probe = json.loads((runtime.parent / "probe.json").read_bytes())
    if (
        hashlib.sha256((runtime / RULE).read_bytes()).hexdigest()
        != probe["probe_rule_sha256"]
    ):
        raise ValueError(
            "the installed optimization rule differs from the tested probe"
        )

    output = args.output.resolve()
    output.mkdir()
    inputs, expected = prepare_inputs(args.input, output / "shards", args.rows)
    reference = dict(
        zip(expected["row_id"].to_pylist(), expected["text"].to_pylist(), strict=True)
    )
    if len(reference) < args.ranks:
        parser.error("at least one filtered row is needed per rank")

    trials = []
    # Reserve the same capacity for data operators at each world size.
    cpu_slots = args.ranks + 4
    with setup_cluster(output, RAY_NODES, None, cpus=cpu_slots):
        ctx = ray.data.DataContext.get_current()
        ctx.execution_options.preserve_order = True
        ctx.enable_progress_bars = False
        ctx.enable_tensor_extension_casting = False
        ctx.max_tasks_in_flight_per_actor = 1
        ctx.execution_no_progress_timeout_s = 90
        nodes = sorted(node["NodeID"] for node in ray.nodes() if node["Alive"])
        if len(nodes) != RAY_NODES:
            raise RuntimeError("expected two live Ray nodes")
        placements = [nodes[rank % RAY_NODES] for rank in range(args.ranks)]
        trainers = [
            Trainer.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
            ).remote(rank)
            for rank, node in enumerate(placements)
        ]
        try:
            store = dist.TCPStore(
                "127.0.0.1", 0, is_master=True, wait_for_workers=False, use_libuv=False
            )
            located = ray.get(
                [worker.open.remote(store.port, args.ranks) for worker in trainers],
                timeout=90,
            )
            if located != placements:
                raise RuntimeError("rank placement differs from the assigned nodes")
            print(
                f"All {args.ranks} Gloo ranks joined on the assigned Ray nodes",
                flush=True,
            )
            for round_no in range(args.rounds):
                offset = round_no % len(policies)
                order = policies[offset:] + policies[:offset]
                for context in (
                    args.contexts if round_no % 2 == 0 else reversed(args.contexts)
                ):
                    for policy in order:
                        mode, bundle_bytes, first_bundle_bytes = policy_settings[policy]
                        trial = {
                            "round": round_no,
                            "mode": policy,
                            **execute(
                                inputs,
                                reference,
                                trainers,
                                mode,
                                bundle_bytes,
                                first_bundle_bytes,
                                context,
                                args.batch_rows,
                            ),
                        }
                        trials.append(trial)
                        print(json.dumps(trial), flush=True)
            ray.get([worker.close.remote() for worker in trainers], timeout=20)
        finally:
            for worker in trainers:
                ray.kill(worker)
    with args.input.open("rb") as fixture:
        source = hashlib.file_digest(fixture, "sha256").hexdigest()
    receipt = {
        "source_sha256": source,
        "input_rows": args.rows,
        "filtered_rows": len(reference),
        "ray_commit": ray.__commit__,
        "torch_version": torch.__version__,
        "probe": probe,
        "batch_rows": args.batch_rows,
        "ray_nodes": RAY_NODES,
        "ray_cpu_slots": cpu_slots,
        "training_ranks": args.ranks,
        "training_seed": SEED,
        "summary": summarize_epochs(trials, policies),
        "trials": trials,
    }
    (output / "results.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
