"""Replay the frozen teacher-context scores with shared questions removed."""

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import random
from statistics import mean
from zipfile import ZipFile

from audit import fingerprint, load


ARCHIVE_SHA256 = "6f03f81076236617479583de232da90fc8f2ecefb08bca3c657b760df5eb1eac"


def bootstrap(differences, seed=42, rounds=20000):
    rng = random.Random(seed)
    count = len(differences)
    means = sorted(mean(rng.choices(differences, k=count)) for _ in range(rounds))
    return [means[int(rounds * fraction)] for fraction in (0.025, 0.975)]


def replay(archive, cohort, protocol, comparison, training_pack_digests):
    expected = {row["source_row"]: row["answer"].replace(",", "") for row in cohort}
    settings = str(protocol["settings"]["max_new_tokens"])
    old_counts = {row["source_row"]: row for row in comparison["correct_seeds_per_question"]}
    responses = defaultdict(dict)
    with ZipFile(archive) as stream:
        names = set(stream.namelist())
        for seed in protocol["seeds"]:
            for arm in protocol["arms"]:
                name = f"seed-{seed}/{arm}/evaluation.json"
                assert name in names
                payload = json.loads(stream.read(name))
                assert payload["adapter_sha256"] == protocol["checkpoint_sha256"][f"{seed}/{arm}"]
                training = json.loads(stream.read(f"seed-{seed}/{arm}/training-receipt.json"))
                assert training["adapter_sha256"] == payload["adapter_sha256"]
                assert training["data_receipt_sha256"] == protocol["pack_sha256"][arm]
                assert training["selected_sha256"] == training_pack_digests[arm]
                assert [row["source_row"] for row in payload["rows"]] == list(expected)
                outcomes = {}
                for row in payload["rows"]:
                    iid = row["source_row"]
                    assert str(row["gold"]).replace(",", "") == expected[iid]
                    solution = row["results"][settings]
                    correct = solution["state"] == "correct"
                    assert correct == (
                        solution["state"] != "unfinished" and str(solution["answer"]) == str(row["gold"])
                    )
                    outcomes[iid] = correct
                responses[arm][seed] = outcomes
    for iid, marks in old_counts.items():
        for arm, seeds in responses.items():
            assert [seed for seed, rows in seeds.items() if rows[iid]] == marks[arm]
    return responses, list(expected)


def score(responses, question_ids):
    numerator = {arm: sum(outcomes[iid] for outcomes in seeds.values() for iid in question_ids)
                 for arm, seeds in responses.items()}
    total = len(question_ids) * len(responses["verified"])
    contrasts = {}
    for left, right in (("verified", "no_evidence"), ("verified", "perturbed")):
        differences = [
            mean(responses[left][seed][iid] - responses[right][seed][iid] for seed in responses[left])
            for iid in question_ids
        ]
        contrasts[f"{left}_minus_{right}"] = {
            "percentage_points": 100 * mean(differences),
            "paired_question_bootstrap_95_pp": [100 * val for val in bootstrap(differences)],
        }
    return {"question_groups": len(question_ids), "per_arm_denominator": total,
            "per_arm_correct": numerator, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("overlap_audit", "cohort", "protocol", "comparison", "results_archive", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    assert fingerprint(args.results_archive) == ARCHIVE_SHA256
    audit, cohort, protocol, comparison = map(load, (args.overlap_audit, args.cohort, args.protocol, args.comparison))
    cohort_sha = fingerprint(args.cohort)
    assert cohort_sha == audit["gsm8k_panel_sha256"]["gsm8k/teacher-96"] == protocol["cohort_sha256"]
    assert cohort_sha == comparison["cohort_sha256"]
    assert fingerprint(args.protocol) == comparison["protocol_sha256"]
    assert protocol["test_sha256"] == audit["gsm8k_test_sha256"]
    pack_digests = {}
    for arm in protocol["arms"]:
        training_audit = audit["suites"][f"teacher-{arm}"]
        assert training_audit["training"]["rows"] == 24
        assert not training_audit["benchmarks"]["gsm8k/teacher-96"]["hits"]
        pack_digests[arm] = training_audit["training"]["sha256"]
    responses, ids = replay(args.results_archive, cohort, protocol, comparison, pack_digests)
    overlaps = audit["benchmark_overlap"]["processbench/gsm8k"]["gsm8k/teacher-96"]["matches"]
    excluded = {int(iid.rsplit(":", 1)[1]) for row in overlaps for iid in row["gsm8k_ids"]
                if "heldout" in row["frozen_partitions"]}
    assert excluded and excluded <= set(ids)
    remaining = [iid for iid in ids if iid not in excluded]
    original = score(responses, ids)
    assert original["per_arm_correct"] == {"verified": 45, "perturbed": 44, "no_evidence": 39}
    result = {"source_rows_shared_with_frozen_processbench_holdout": sorted(excluded),
              "archive_sha256": ARCHIVE_SHA256, "cohort_sha256": cohort_sha,
              "training_pack_digests": pack_digests,
              "overlap_audit_sha256": fingerprint(args.overlap_audit),
              "original": original, "disjoint_sensitivity": score(responses, remaining)}
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["analysis", "questions", "verified", "perturbed", "no_evidence", "denominator"])
    for label in ("original", "disjoint_sensitivity"):
        section = result[label]
        writer.writerow([label, section["question_groups"], *(section["per_arm_correct"][arm]
                         for arm in ("verified", "perturbed", "no_evidence")), section["per_arm_denominator"]])
    print(table.getvalue(), end="")


if __name__ == "__main__":
    main()
