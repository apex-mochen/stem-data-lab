"""Find repeatable and sign-changing differences in a paired ADE archive."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from train_reselection import ARMS, SEEDS, file_sha, write
from verify_training_binding import verify_archive


def classify(deltas):
    gains, losses = deltas.count(1), deltas.count(-1)
    if gains and losses:
        return "mixed"
    if not gains and not losses:
        return "unchanged"
    return ("repeat_" if max(gains, losses) >= 2 else "single_") + ("gain" if gains else "loss")


def review(path):
    digest = file_sha(path)
    with TemporaryDirectory() as tmp:
        checks = verify_archive(path, None, Path(tmp))
    with ZipFile(path) as archive:
        cohort = json.loads(archive.read("cohort.json"))
        comparison = json.loads(archive.read("comparison.json"))
        indices = [q["index"] for q in cohort["examples"]]
        if len(indices) != len(set(indices)) or tuple(cohort["seeds"]) != SEEDS:
            raise ValueError("Expected distinct holdout IDs and the frozen seed order")
        runs = {}
        for seed in SEEDS:
            for arm in ARMS:
                rows = json.loads(archive.read(f"{arm}-{seed}/evaluation.json"))["outcomes"]
                if [r["index"] for r in rows] != indices:
                    raise ValueError("Different holdout order")
                for row in rows:
                    n = row["generated_tokens"]
                    if (type(n) is not int or not 0 <= n <= cohort["max_new_tokens"]
                            or type(row["finished"]) is not bool
                            or row["finished"] != (n < cohort["max_new_tokens"])):
                        raise ValueError("Inconsistent EOS and length")
                runs[seed, arm] = rows
    if file_sha(path) != digest:
        raise ValueError("Archive changed during replay")
    report = dict(archive_sha256=digest, seeds=SEEDS, questions=len(indices),
                  comparison_sha256=checks["comparison_sha256"], training_eligible=False)
    for metric in ("marked_correct", "last_number_correct"):
        counts = Counter()
        cases = []
        net = 0
        for pos, index in enumerate(indices):
            pairs = [[runs[seed, arm][pos] for arm in ARMS] for seed in SEEDS]
            delta = [int(b[metric]) - int(a[metric]) for a, b in pairs]
            net += sum(delta)
            tag = classify(delta)
            counts[tag] += 1
            if tag != "unchanged":
                cases.append(dict(index=index, category=tag, deltas=delta,
                                  unfinished_seeds=[s for s, pair in zip(SEEDS, pairs, strict=True)
                                                    if not all(row["finished"] for row in pair)]))
        score = comparison["paired_over_questions"][metric]
        if abs(net / (len(indices) * len(SEEDS)) - score["delta"]) > 1e-12:
            raise ValueError("Question changes disagree with the archived score")
        report[metric] = dict(counts=dict(counts), score=score, cases=cases)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.archive)
    write(args.output, result)
    print(result["marked_correct"]["counts"])
