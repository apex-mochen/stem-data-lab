"""Summarize two-node Ray split timings and independently audited rank layouts."""

import argparse
import json
from pathlib import Path

from summarize_streaming_split import summarize, summarize_equal, verify_receipts

SOURCE_FIELDS = (
    "candidate_rule",
    "input_rows",
    "input_order_sha256",
    "reference_rows",
    "reference_sha256",
    "batch_rows",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def describe_trial(receipt):
    placements = receipt["rank_placements"]
    if (
        receipt["nodes"] != 2
        or receipt["world_size"] != 4
        or len(placements) != 4
        or len(set(placements)) != 2
        or placements[:2] != placements[2:]
    ):
        raise ValueError("the receipt must place two readers on each of two Ray nodes")
    runs = []
    for run in receipt["runs"]:
        ranks = run["ranks"]
        if [rank["node_id"] for rank in ranks] != placements:
            raise ValueError("actual rank placement differs from the planned nodes")
        runs.append(
            {
                **run,
                "ranks": [
                    {
                        **{
                            k: v
                            for k, v in rank.items()
                            if k not in ("host", "node_id")
                        },
                        "node": idx % 2,
                    }
                    for idx, rank in enumerate(ranks)
                ],
                "distinct_hostnames": len({rank["host"] for rank in ranks}),
            }
        )
    return {"round": receipt["round"], "runs": runs}


def compare_case(rounds, lossless=None):
    mode = rounds[0].get("preserve_order", True), rounds[0]["locality_hints"]
    trials = []
    for receipt in rounds + ([lossless] if lossless else []):
        if (receipt.get("preserve_order", True), receipt["locality_hints"]) != mode:
            raise ValueError(
                "a scenario must use the same ordering and hints in all trials"
            )
        trials.append(describe_trial(receipt))
    if lossless:
        summary = summarize(rounds, lossless)["equal_split_summary"]
    else:
        summary = summarize_equal(rounds)
    return {
        "runtime": rounds[0]["system"],
        "ray_commit": rounds[0]["ray_commit"],
        "preserve_order": mode[0],
        "locality_hints_supplied": mode[1],
        "summary": summary,
        "retained_set_variants": {
            policy: len(
                {
                    run["retained_rows_sha256"]
                    for receipt in rounds
                    for run in receipt["runs"]
                    if run["mode"] == policy
                }
            )
            for policy in ("review", "coalesce", "preserve")
        },
        "trials": trials[: len(rounds)],
        "lossless_control": trials[-1] if lossless else None,
    }


def network_delta(directory):
    def sample(path):
        values = path.read_text(encoding="utf8").split()
        if len(values) != 6:
            raise ValueError("expected a hostname and two interface counters per node")
        return {values[i]: (int(values[i + 1]), int(values[i + 2])) for i in (0, 3)}

    result = {}
    for path in sorted(directory.glob("*-net-before.txt")):
        name = path.name.removesuffix("-net-before.txt")
        before = sample(path)
        after = sample(directory / f"{name}-net-after.txt")
        if len(before) != 2 or before.keys() != after.keys():
            raise ValueError("network samples must cover both containers")
        result[name] = {}
        for node, (rx, tx) in before.items():
            received, sent = after[node][0] - rx, after[node][1] - tx
            if received <= 0 or sent <= 0:
                raise ValueError(
                    "expected traffic in both directions on the private network"
                )
            result[name][node] = {"received_bytes": received, "sent_bytes": sent}
    if not result:
        raise ValueError("no complete container network samples found")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        action="append",
        nargs=4,
        required=True,
        metavar=("NAME", "R0", "R1", "R2"),
    )
    parser.add_argument(
        "--lossless", action="append", nargs=2, default=[], metavar=("NAME", "RUN")
    )
    parser.add_argument("--network-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lossless = dict(args.lossless)
    cases = {}
    shared = None
    for name, *files in args.case:
        if name in cases:
            parser.error(f"duplicate scenario: {name}")
        rounds = [read(p) for p in files]
        verify_receipts(rounds)
        source = {key: rounds[0][key] for key in SOURCE_FIELDS}
        if shared and shared != source:
            raise ValueError("scenarios use different inputs or probe rules")
        shared = source
        cases[name] = compare_case(
            rounds, read(lossless.pop(name)) if name in lossless else None
        )
    if lossless:
        parser.error("a lossless control has no matching scenario")
    result = {"fixture": shared, "cases": cases}
    if args.network_dir:
        result["container_interface_traffic"] = network_delta(args.network_dir)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
