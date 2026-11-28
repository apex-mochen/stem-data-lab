"""Calibrate overlap filters on source-linked math variants and audit real split pairs."""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from audit_gsm8k import QuestionIndex, read_questions, tokenize


POSITIVE_TYPES = {"problem understanding", "distraction insertion"}
NEGATIVE_TYPES = {"numerical substitution", "adding operation", "reversing operation"}
THRESHOLDS = tuple(i / 20 for i in range(1, 21))
METHODS = ("char_union_13", "token_pair_5", "token_pair_5_numbers", "idf_pair_numbers")


def char_grams(question):
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", question).lower()).strip()
    return {text[i : i + 13] for i in range(len(text) - 12)}


def numeric_tokens(question):
    return Counter(token for token in tokenize(question) if token[0].isdecimal())


def term_features(tokens):
    return {(token,) for token in tokens} | set(zip(tokens, tokens[1:]))


class WeightedTermIndex:
    """Reference-normalized unigram and bigram scores weighted by inverse document frequency."""

    def __init__(self, reference):
        features = [term_features(tokenize(question)) for question in reference]
        self.postings = defaultdict(list)
        for ref_id, terms in enumerate(features):
            for term in terms:
                self.postings[term].append(ref_id)
        self.weights = {
            term: math.log1p(len(features) / len(posting))
            for term, posting in self.postings.items()
        }
        self.totals = [
            math.fsum(self.weights[term] for term in sorted(terms)) for terms in features
        ]

    def scores(self, tokens):
        matched = defaultdict(float)
        for term in sorted(term_features(tokens)):
            posting = self.postings.get(term)
            if posting:
                weight = self.weights[term]
                for ref_id in posting:
                    matched[ref_id] += weight
        return (
            (ref_id, min(1.0, weight / self.totals[ref_id])) for ref_id, weight in matched.items()
        )


def evaluate(scores, threshold):
    counts = Counter()
    kinds = Counter()
    for score, positive, kind in scores:
        predicted = score >= threshold
        outcome = {
            (True, True): "tp",
            (False, True): "fp",
            (True, False): "fn",
            (False, False): "tn",
        }[positive, predicted]
        counts[outcome] += 1
        kinds[(kind, predicted)] += 1
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "by_perturbation": {
            kind: {
                "flagged": kinds[(kind, True)],
                "total": kinds[(kind, True)] + kinds[(kind, False)],
            }
            for kind in sorted(POSITIVE_TYPES | NEGATIVE_TYPES)
        },
    }


class OverlapScorer:
    def __init__(self, reference):
        self.index = QuestionIndex(reference)
        self.weighted_index = WeightedTermIndex(reference)
        self.char_union = set().union(*(char_grams(question) for question in reference))
        self.reference_numbers = [numeric_tokens(question) for question in reference]

    def score(self, question):
        exact, candidates = self.index.match(question)
        char = char_grams(question)
        if exact:
            return (len(char & self.char_union) / max(1, len(char)), 1.0, 1.0, 1.0)
        numbers = numeric_tokens(question)
        return (
            len(char & self.char_union) / max(1, len(char)),
            max(candidates.values(), default=0.0),
            max(
                (
                    score
                    for ref_id, score in candidates.items()
                    if self.reference_numbers[ref_id] <= numbers
                ),
                default=0.0,
            ),
            max(
                (
                    score
                    for ref_id, score in self.weighted_index.scores(tokenize(question))
                    if self.reference_numbers[ref_id] <= numbers
                ),
                default=0.0,
            ),
        )


def calibration_group(question):
    digest = hashlib.sha256(question.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 2 == 0


def review_split_pairs(train, index, labels):
    ranked = []
    for train_row, question in enumerate(train):
        exact, scores = index.match(question)
        if exact:
            ranked.append((1.0, train_row, min(exact)))
        elif scores:
            test_row = max(scores, key=lambda row: (scores[row], -row))
            ranked.append((scores[test_row], train_row, test_row))
    ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
    top = ranked[: len(labels)]
    if [(i, j) for _, i, j in top] != [(row["train_row"], row["test_row"]) for row in labels]:
        raise ValueError("reviewed pairs do not match the deterministic selection")
    return [{**label, "token_pair_5": score} for label, (score, _, _) in zip(labels, top)]


def benchmark(variants_path, train_path, test_path, labels_path):
    variants_blob = variants_path.read_bytes()
    variants = [json.loads(line) for line in variants_blob.splitlines() if line.strip()]
    train, train_hash = read_questions(train_path)
    test, test_hash = read_questions(test_path)
    scorer = OverlapScorer(test)
    test_ids = {tokenize(question): index for index, question in enumerate(test)}
    calibration = {method: [] for method in METHODS}
    heldout = {method: [] for method in METHODS}
    seeds = {"calibration": set(), "heldout": set()}
    for row in variants:
        kind = row["perturbation_type"]
        same_answer = str(row["answer"]).strip() == str(row["seed_answer"]).strip()
        if not (
            (kind in POSITIVE_TYPES and same_answer) or (kind in NEGATIVE_TYPES and not same_answer)
        ):
            continue
        seed = tokenize(row["seed_question"])
        if seed not in test_ids:
            raise ValueError("variant source not found among reference questions")
        is_calibration = calibration_group(test[test_ids[seed]])
        target = calibration if is_calibration else heldout
        seeds["calibration" if is_calibration else "heldout"].add(test_ids[seed])
        for method, score in zip(METHODS, scorer.score(row["question"])):
            target[method].append((score, same_answer, kind))

    measured = {}
    for method in METHODS:
        sweep = [(t, evaluate(calibration[method], t)) for t in THRESHOLDS]
        threshold, calibration_result = max(
            sweep, key=lambda row: (row[1]["f1"], row[1]["precision"], row[0])
        )
        measured[method] = {
            "threshold": threshold,
            "calibration": calibration_result,
            "heldout": evaluate(heldout[method], threshold),
        }
        measured[method]["official_train_flags"] = 0

    for question in train:
        for method, score in zip(METHODS, scorer.score(question)):
            measured[method]["official_train_flags"] += score >= measured[method]["threshold"]

    label_data = json.loads(labels_path.read_text(encoding="utf-8"))
    if label_data["train_sha256"] != train_hash or label_data["test_sha256"] != test_hash:
        raise ValueError("label file was created for different GSM8K inputs")
    reviewed = review_split_pairs(train, scorer.index, label_data["pairs"])

    return {
        "schema_version": 1,
        "sources": {
            "gsm_plus_sha256": hashlib.sha256(variants_blob).hexdigest(),
            "gsm8k_train_sha256": train_hash,
            "gsm8k_test_sha256": test_hash,
        },
        "counts": {
            "calibration_seed_questions": len(seeds["calibration"]),
            "heldout_seed_questions": len(seeds["heldout"]),
            "calibration_variants": len(calibration[METHODS[0]]),
            "heldout_variants": len(heldout[METHODS[0]]),
            "official_train_rows": len(train),
            "reviewed_split_pairs": len(reviewed),
        },
        "methods": measured,
        "reviewed_label_counts": dict(Counter(row["label"] for row in reviewed)),
        "reviewed_split_pairs": reviewed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=Path("labels/gsm8k-split-pairs.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/overlap-calibration.json"))
    args = parser.parse_args()
    result = benchmark(args.variants, args.train, args.test, args.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
