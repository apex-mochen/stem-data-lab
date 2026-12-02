"""Measure numeric-copy cues in existing reciprocal GSM8K answer assignments."""

import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

import numpy as np


SPLIT_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
LITERAL = re.compile(r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
STEP = re.compile(r"<<[^<>\r\n]+>>")
SEEDS = (17, 29, 43)
STYLES = ("annotated", "plain")
TOLERANCE = 1e-5


def sha(data):
    return hashlib.sha256(data).hexdigest()


def numeric(value):
    return Decimal(value.replace(",", ""))


def read_cohort(path, primary):
    raw = path.read_bytes()
    packet = json.loads(raw)
    if primary:
        pairs = [
            [(row["id"], row["answer"]) for row in pair] for pair in packet["pairs"]
        ]
        indices = None
    else:
        qs = packet["questions"]
        index = {row["row"]: i for i, row in enumerate(qs)}
        indices = [
            (i, index[row["foil_row"]])
            for i, row in enumerate(qs)
            if row["row"] < row["foil_row"]
        ]
        for i, j in indices:
            if (
                qs[j]["foil_row"] != qs[i]["row"]
                or qs[j]["foil"] != qs[i]["gold"]
                or qs[i]["foil"] != qs[j]["gold"]
            ):
                raise ValueError("Expected reciprocal held-out examples")
        pairs = [
            [(qs[i]["question_sha256"], qs[i]["gold"]) for i in group]
            for group in indices
        ]
    margins, train = {}, {}
    for run in packet["runs"]:
        key = (run["format"], run["seed"])
        if key in margins:
            raise ValueError("Repeated training recipe or seed")
        if primary:
            scores = run["gold_minus_foil"]["original"]
            stream = run["stream_sha256"]
        else:
            scores = np.asarray(run["margins_in_question_order"]["question"])[indices]
            stream = run["training_stream_sha256"]
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (len(pairs), 2) or not np.isfinite(scores).all():
            raise ValueError("Expected two finite answer margins per pair")
        margins[key] = scores.sum(axis=1)
        train[key] = (run["initial_weights_sha256"], stream)
    if set(margins) != {(style, seed) for style in STYLES for seed in SEEDS}:
        raise ValueError("Expected all six training runs")
    return pairs, margins, train, sha(raw)


def pair_features(pair, source):
    ids, printed = zip(*pair)
    if re.sub(r"[0-9]", "#", printed[0]) != re.sub(r"[0-9]", "#", printed[1]):
        raise ValueError("Different printed answer shapes")
    values = [numeric(x) for x in printed]
    cue, matches, step_count, literals = 0, [], 0, 0
    for side, uid in enumerate(ids):
        row = source[uid]
        if numeric(row["answer"].rsplit("#### ", 1)[1].strip()) != values[side]:
            raise ValueError("Archived candidate differs from the official answer")
        tokens = [numeric(value) for value in LITERAL.findall(row["question"])]
        own, foil = values[side] in tokens, values[1 - side] in tokens
        matches.append([own, foil])
        cue += int(own) - int(foil)
        literals += len(tokens)
        step_count += len(STEP.findall(row["answer"]))
    return {
        "ids": list(ids),
        "cue": cue,
        "presence_gold_foil": matches,
        "answer_chars": len(printed[0]),
        "question_literals": literals,
        "calculator_spans": step_count,
    }


def credit(values):
    return np.where(values > TOLERANCE, 1.0, np.where(values < -TOLERANCE, 0.0, 0.5))


def interval(values):
    """Resample reciprocal pairs or matched doublets, keeping training seeds together."""
    if values.size == 0:
        return {"n": 0, "mean": None, "ci95": None, "by_seed": {}}
    per_unit = values.mean(axis=0)
    bounds = None
    if len(per_unit) >= 5:
        rng = np.random.default_rng(20261202)
        draws = rng.choice(per_unit, size=(5000, len(per_unit))).mean(axis=1)
        bounds = np.quantile(draws, [0.025, 0.975]).tolist()
    return {
        "n": len(per_unit),
        "mean": float(per_unit.mean()),
        "ci95": bounds,
        "by_seed": {str(k): float(v) for k, v in zip(SEEDS, values.mean(axis=1))},
    }


def match_strata(features):
    """Pair opposite cue directions within answer width, number load and work-step bands."""
    buckets = defaultdict(lambda: defaultdict(list))
    for index, item in enumerate(features):
        if not item["cue"]:
            continue
        # Values are sums over both questions, fixed before inspecting model scores.
        key = (
            item["answer_chars"],
            item["question_literals"] >= 8,
            item["calculator_spans"] >= 6,
        )
        sign = int(np.sign(item["cue"]))
        buckets[key][sign].append(index)
    matches = []
    for group in buckets.values():
        for members in group.values():
            members.sort(key=lambda i: tuple(sorted(features[i]["ids"])))
        matches.extend(zip(group[1], group[-1]))
    return matches


def summarize(pairs, margins, source):
    features = [pair_features(pair, source) for pair in pairs]
    cues = np.sign([item["cue"] for item in features])
    indicative = cues != 0
    accuracy = {
        style: credit(np.stack([margins[style, seed] for seed in SEEDS]))
        for style in STYLES
    }
    following = {
        s: np.where(
            cues[indicative] > 0, values[:, indicative], 1 - values[:, indicative]
        )
        for s, values in accuracy.items()
    }
    directions = {
        "favors_gold": cues > 0,
        "favors_foil": cues < 0,
        "neutral": cues == 0,
    }
    strata = {}
    for name, mask in directions.items():
        sub = [features[i] for i in np.flatnonzero(mask)]
        strata[name] = {
            "pairs": len(sub),
            "mean_pair_features": {
                field: float(np.mean([f[field] for f in sub])) if sub else None
                for field in ("answer_chars", "question_literals", "calculator_spans")
            },
            "assignment_accuracy": {
                s: interval(values[:, mask]) for s, values in accuracy.items()
            },
            "plain_minus_annotated": interval(
                (accuracy["plain"] - accuracy["annotated"])[:, mask]
            ),
        }
    matches = match_strata(features)
    pos = [i for i, j in matches]
    neg = [j for i, j in matches]
    matched_follow = {
        s: (values[:, pos] + 1 - values[:, neg]) / 2 for s, values in accuracy.items()
    }
    return {
        "pairs": len(pairs),
        "informative_pairs": int(indicative.sum()),
        "literal_only_assignment_accuracy": float(np.mean((cues + 1) / 2)),
        "strata": strata,
        "follows_cue": {s: interval(values) for s, values in following.items()},
        "cue_following_plain_minus_annotated": interval(
            following["plain"] - following["annotated"]
        ),
        "matched_cue_following": {
            s: interval(values) for s, values in matched_follow.items()
        },
        "matched_plain_minus_annotated": interval(
            matched_follow["plain"] - matched_follow["annotated"]
        ),
        "matched_doublets": [
            [features[i]["ids"], features[j]["ids"]] for i, j in matches
        ],
        "manifest": features,
    }


def audit(split, results):
    data = split.read_bytes()
    if sha(data) != SPLIT_SHA:
        raise ValueError("Expected the pinned, unmodified GSM8K test split")
    rows = [json.loads(line) for line in data.splitlines()]
    source = {sha(row["question"].encode()): row for row in rows}
    if len(source) != len(rows):
        raise ValueError("The test split repeated a question")
    previous = set()
    previous_train = None
    cohorts = {}
    for label, name, primary in (
        ("primary", "question-assignment.json", True),
        ("replication", "answer-choice-probe.json", False),
        ("validation", "numeric-cues-validation-margins.json", True),
    ):
        pairs, margins, train, fingerprint = read_cohort(results / name, primary)
        ids = [uid for pair in pairs for uid, _ in pair]
        if len(set(ids)) != len(ids) or previous.intersection(ids):
            raise ValueError("A held-out question belongs to multiple pairs or cohorts")
        if previous_train is not None and train != previous_train:
            raise ValueError("The cohorts used different training fingerprints")
        previous.update(ids)
        previous_train = train
        cohorts[label] = {
            "input": name,
            "input_sha256": fingerprint,
            **summarize(pairs, margins, source),
        }
    return {
        "test_sha256": SPLIT_SHA,
        "seeds": SEEDS,
        "tie_tolerance_nats": TOLERANCE,
        "bootstrap_draws": 5000,
        "bootstrap_seed": 20261202,
        "cohorts": cohorts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_jsonl", type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).parent / "results"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(audit(args.test_jsonl, args.results), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
