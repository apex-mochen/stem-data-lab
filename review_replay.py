"""Write and reconcile a bounded review queue without treating pending reviews as negatives."""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path


DECISIONS = {"same_problem", "same_template", "different", "unsure"}
CSV_FIELDS = ("run_id", "row_id", "decision", "note")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def write_csv(path, run_id, rows, *, show_questions=False):
    display = ("text", "reference_1", "reference_2", "reference_3") if show_questions else ()
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS + display)
        writer.writeheader()
        for row in rows:
            record = {
                "run_id": run_id,
                "row_id": row["row_id"],
                "decision": row.get("decision", ""),
                "note": "",
            }
            if show_questions:
                values = [row["text"], *(match["text"] for match in row["matches"])]
                for field, value in zip(display, values):
                    record[field] = (
                        "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value
                    )
            writer.writerow(record)


def confusion(selected_ids, gold):
    selected_ids = set(selected_ids)
    if not selected_ids <= gold.keys():
        raise ValueError("predictions contain rows missing from the evaluation labels")
    tp = sum(row["positive"] and row_id in selected_ids for row_id, row in gold.items())
    fp = len(selected_ids) - tp
    positives = sum(row["positive"] for row in gold.values())
    negatives = len(gold) - positives
    return {
        "rows": len(gold),
        "tp": tp,
        "fp": fp,
        "fn": positives - tp,
        "tn": negatives - fp,
        "precision": tp / len(selected_ids) if selected_ids else None,
        "recall": tp / positives if positives else None,
        "false_positive_rate": fp / negatives if negatives else None,
        "false_positive_kinds": dict(
            Counter(
                gold[row_id]["kind"]
                for row_id in sorted(selected_ids)
                if not gold[row_id]["positive"]
            )
        ),
    }


def reconcile(run_dir, csv_path):
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for name in ("queue.jsonl", "gold.jsonl"):
        expected = manifest["artifacts"].get(name)
        if expected is not None and sha256(run_dir / name) != expected:
            raise ValueError(f"{name} changed after queue export")
    queue = read_jsonl(run_dir / "queue.jsonl")
    expected_ids = {row["row_id"] for row in queue}
    decisions = {}
    rows_seen = set()
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not set(CSV_FIELDS) <= set(reader.fieldnames or ()):
            raise ValueError("review CSV must contain run_id, row_id, decision, and note")
        for row in reader:
            row_id = row["row_id"]
            if (
                row["run_id"] != manifest["run_id"]
                or row_id not in expected_ids
                or row_id in rows_seen
            ):
                raise ValueError(f"unknown, duplicate, or foreign review row {row_id!r}")
            rows_seen.add(row_id)
            decision = (row["decision"] or "").strip()
            if decision and decision not in DECISIONS:
                raise ValueError(f"invalid review decision on {row_id!r}: {decision!r}")
            if decision:
                decisions[row_id] = {
                    "row_id": row_id,
                    "decision": decision,
                    "note": row["note"] or "",
                }

    resolved = {row_id: row for row_id, row in decisions.items() if row["decision"] != "unsure"}
    report = {
        "run_id": manifest["run_id"],
        "review_csv_sha256": sha256(csv_path),
        "queued": len(queue),
        "pending": len(queue) - len(decisions),
        "unsure": len(decisions) - len(resolved),
        "decided": len(resolved),
        "decisions": [decisions[row["row_id"]] for row in queue if row["row_id"] in decisions],
    }
    if "gold.jsonl" in manifest["artifacts"]:
        gold = {row["row_id"]: row for row in read_jsonl(run_dir / "gold.jsonl")}
        decided_gold = {row_id: gold[row_id] for row_id in resolved}
        rejected = {row_id for row_id, row in resolved.items() if row["decision"] == "same_problem"}
        report["decided_subset_metrics"] = confusion(rejected, decided_gold)
        report["end_to_end_confirmed_recall"] = confusion(rejected, gold)["recall"]
    return report


SOURCES = ("gsm8k", "qqp", "paws-x-zh")
SUITES = ("gsm8k", "paws-x-zh", "qqp")
POLICIES = ("suite_only", "source_24", "bucket_1", "source_32")
BUDGET = 319


def reservations(policy):
    if policy == "suite_only":
        return None, {}
    if policy == "bucket_1":
        return "review_group", dict.fromkeys([*(f"bucket-{i:02}" for i in range(96)), "unseen-source"], 1)
    if policy in ("source_24", "source_32"):
        return "source", dict.fromkeys(SOURCES, 24 if policy == "source_24" else 32)
    raise ValueError(f"unknown review allocation {policy!r}")


def quota_selection(rows, policy):
    # Columns: assigned source, text domain, bucket, exact label, global rank,
    # then three suite ranks. -1 means ineligible for that ranking.
    eligible = sorted((i for i, row in enumerate(rows) if row[4] >= 0), key=lambda i: rows[i][4])
    selected = set()
    for col in range(5, 8):
        ranked = sorted((i for i in eligible if rows[i][col] >= 0), key=lambda i: rows[i][col])
        selected.update(ranked[:48])
    key, groups = reservations(policy)
    wins = Counter()
    for i in eligible:
        name = f"bucket-{rows[i][2]:02}" if key == "review_group" else SOURCES[rows[i][0]]
        if wins[name] < groups.get(name, 0):
            selected.add(i)
            wins[name] += 1
    for i in eligible:
        if len(selected) == BUDGET:
            break
        selected.add(i)
    return sorted(selected, key=lambda i: rows[i][4])


def quota_report(rows):
    queues = {name: quota_selection(rows, name) for name in POLICIES}
    exact = {i for i, row in enumerate(rows) if row[3]}

    def metrics(selection, scope):
        retained = selection & scope
        positive = exact & scope
        hits = len(retained & positive)
        return dict(
            rows=len(scope),
            selected=len(retained),
            exact=len(positive),
            hits=hits,
            precision=hits / len(retained) if retained else None,
            recall=hits / len(positive) if positive else None,
        )

    all_rows = set(range(len(rows)))
    scopes = {
        key: {name: {i for i, row in enumerate(rows) if row[col] == j} for j, name in enumerate(SOURCES)}
        for key, col in (("assigned_source", 0), ("text_domain", 1))
    }
    summary = {}
    for policy, queue in queues.items():
        selected = set(queue)
        summary[policy] = {
            "all": metrics(selected, all_rows),
            "queue_ordinals_sha256": hashlib.sha256(
                json.dumps(queue, separators=(",", ":")).encode()
            ).hexdigest(),
            **{
                key: {name: metrics(selected, scope) for name, scope in source_scopes.items()}
                for key, source_scopes in scopes.items()
            },
        }
    swaps = []
    for left, right in combinations(queues, 2):
        old, new = set(queues[left]), set(queues[right])
        removed, added = old - new, new - old
        swaps.append(
            dict(
                left=left,
                right=right,
                shared=len(old & new),
                removed=len(removed),
                added=len(added),
                removed_exact=len(removed & exact),
                added_exact=len(added & exact),
                exact_swaps_by_assigned_source={
                    name: {
                        "removed": len(removed & exact & scope),
                        "added": len(added & exact & scope),
                    }
                    for name, scope in scopes["assigned_source"].items()
                },
            )
        )
    return {
        "rows": len(rows),
        "budget": BUDGET,
        "suite_seats_each": 48,
        "threshold": 0.3,
        "rank_fixture_columns": [
            "assigned_source",
            "text_domain",
            "hash_bucket",
            "exact_copy",
            "global_rank",
            *[f"rank:{name}" for name in SUITES],
        ],
        "source_codes": dict(enumerate(SOURCES)),
        "logical_ranks_sha256": hashlib.sha256(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
        ).hexdigest(),
        "different_assigned_source_and_text_domain": sum(row[0] != row[1] for row in rows),
        "policies": summary,
        "pairwise_swaps": swaps,
    }


def prepare_quota_replay(args):
    import pyarrow.parquet as pq

    # Both receipts are published in the Data-Juicer group-routing experiment.
    exact_receipt = json.loads(args.exact_receipt.read_text())
    if (
        sha256(args.archive) != exact_receipt["archived_score_file_sha256"]
        or sha256(args.witnesses) != exact_receipt["archived_witnesses_sha256"]
    ):
        raise ValueError("archived score or witness digest differs")
    prior = {
        r["id"]: (r["text"], r["domain"])
        for r in pq.read_table(args.archive, columns=["id", "text", "domain"]).to_pylist()
    }
    positive = {r["id"] for r in read_jsonl(args.witnesses)}
    measured = json.loads(args.timing_receipt.read_text())["workloads"]["interleaved"]["manifest"]
    paths = [args.shards / s["path"] for s in measured["shards"]]
    if any(sha256(path) != s["sha256"] for path, s in zip(paths, measured["shards"])):
        raise ValueError("interleaved input fingerprint differs")
    records = [record for path in paths for record in pq.read_table(path).to_pylist()]
    ids = [r["id"] for r in records]
    if (
        len(set(ids)) != len(ids)
        or len(ids) != 35189
        or set(ids) != prior.keys()
        or len(positive) != 1450
        or not positive.issubset(prior)
    ):
        raise ValueError("query identities, archive, or exact label count differs")
    rows, rankings = [], [[] for _ in range(4)]
    for i, r in enumerate(records):
        raw, domain = prior[r["id"]]
        bucket = int.from_bytes(hashlib.sha256(r["id"].encode()).digest()[:8], "little") % 96
        if (
            r["text"] != raw
            or r["source"] != r["id"].rsplit(":", 1)[0]
            or r["review_group"] != f"bucket-{bucket:02}"
        ):
            raise ValueError("text, assigned source or bucket mismatch")
        rows.append(
            [
                SOURCES.index(r["source"]),
                SOURCES.index(domain),
                bucket,
                int(r["id"] in positive),
                -1,
                -1,
                -1,
                -1,
            ]
        )
        stats = r["__dj__stats__"]
        score = stats["contamination_ratio"]
        if score <= 0.3:
            continue
        rankings[0].append(
            (
                math.inf if math.isnan(score) else -score,
                -stats["contamination_ngram_count"],
                i,
            )
        )
        for j, name in enumerate(SUITES, 1):
            s = stats["contamination_breakdown"]["suites"][name]
            if s["ratio"] > 0.3:
                rankings[j].append((-s["ratio"], -s["ngram_count"], i))
    for j, ranking in enumerate(rankings):
        for rank, (_, _, i) in enumerate(sorted(ranking)):
            rows[i][j + 4] = rank

    sys.path.insert(0, str(args.dj.resolve()))
    from tools.postprocess.contamination_review import build_review_queue

    sys.path.insert(0, str(args.oracle.resolve().parent))
    spec = importlib.util.spec_from_file_location("quota_oracle", args.oracle)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    with tempfile.TemporaryDirectory() as tmp:
        for policy in POLICIES:
            key, groups = reservations(policy)
            suites = dict.fromkeys(SUITES, 48)
            ranked = oracle.explanations(
                paths,
                budget=BUDGET,
                threshold=0.3,
                suites=suites,
                groups=groups,
                group_key=key,
                unique_id="id",
            )
            output = Path(tmp) / f"{policy}.parquet"
            build_review_queue(
                paths,
                output,
                budget=BUDGET,
                threshold=0.3,
                batch_size=2048,
                suite_reservations=suites,
                group_reservations=groups,
                group_key=key,
                unique_id_key="id",
                require_score_provenance=True,
                explain_selection=True,
            )
            expected = [ids[i] for i in quota_selection(rows, policy)]
            if (
                expected != [r["identity"] for r in ranked]
                or expected != pq.read_table(output, columns=["id"])["id"].to_pylist()
            ):
                raise ValueError(f"rank replay differs from Data-Juicer or full-sort oracle for {policy}")
    with args.ranks.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as sink:
        for row in rows:
            sink.write((json.dumps(row, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="op", required=True)
    prepare = subs.add_parser(
        "prepare-quota-ranks",
        help="rebuild the text-free rank fixture from scored data",
    )
    for flag in (
        "dj",
        "oracle",
        "shards",
        "archive",
        "witnesses",
        "exact_receipt",
        "timing_receipt",
        "ranks",
    ):
        prepare.add_argument("--" + flag.replace("_", "-"), type=Path, required=True)
    replay = subs.add_parser(
        "compare-quotas",
        help="replay fixed-budget review policies using only the standard library",
    )
    replay.add_argument("--ranks", type=Path, default=Path("results/review-quota-ranks.jsonl.gz"))
    replay.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.op == "prepare-quota-ranks":
        prepare_quota_replay(args)
    else:
        with gzip.open(args.ranks, mode="rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        metrics = {"ranks_sha256": sha256(args.ranks), **quota_report(rows)}
        text = json.dumps(metrics, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
