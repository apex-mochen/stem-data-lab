"""Compare exact and near-duplicate question matching on the official GSM8K splits."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[^\w\s]", re.UNICODE)
GRAM_SIZE = 5
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)


def tokenize(question):
    return tuple(TOKEN.findall(unicodedata.normalize("NFKC", question).casefold()))


def grams(tokens):
    return {tokens[i : i + GRAM_SIZE] for i in range(len(tokens) - GRAM_SIZE + 1)}


class QuestionIndex:
    def __init__(self, questions):
        self.exact = defaultdict(set)
        self.postings = defaultdict(list)
        self.sizes = []
        for index, question in enumerate(questions):
            tokens = tokenize(question)
            self.exact[tokens].add(index)
            features = grams(tokens)
            self.sizes.append(len(features))
            for feature in features:
                self.postings[feature].append(index)

    def match(self, question):
        tokens = tokenize(question)
        exact_ids = self.exact.get(tokens, ())
        overlaps = Counter()
        for feature in grams(tokens):
            overlaps.update(self.postings.get(feature, ()))
        scores = {index: count / self.sizes[index] for index, count in overlaps.items()}
        return exact_ids, scores


def read_questions(path):
    data = path.read_bytes()
    questions = [json.loads(line)["question"] for line in data.splitlines() if line.strip()]
    if not questions or any(
        not isinstance(question, str) or not question.strip() for question in questions
    ):
        raise ValueError(f"expected nonempty questions in {path}")
    return questions, hashlib.sha256(data).hexdigest()


def mutations(question):
    tokens = tokenize(question)
    with_context = "Read this problem and show your work. " + question + " Check your answer."
    split = len(tokens) // 2
    with_insertion = " ".join(
        (*tokens[:split], "explain the intermediate calculation", *tokens[split:])
    )
    with_new_numbers = " ".join(
        str(int(token) + 7) if token.isdecimal() else token for token in tokens
    )
    return {
        "wrapped": with_context,
        "inserted_text": with_insertion,
        "integer_substitution": with_new_numbers,
    }


def audit(train_path, test_path):
    train, train_digest = read_questions(train_path)
    test, test_digest = read_questions(test_path)
    index = QuestionIndex(test)
    train_exact = 0
    train_flags = Counter({threshold: 0 for threshold in THRESHOLDS})
    for question in train:
        exact_ids, scores = index.match(question)
        train_exact += bool(exact_ids)
        best = max(scores.values(), default=0.0)
        for threshold in THRESHOLDS:
            train_flags[threshold] += bool(exact_ids) or best >= threshold

    positive = {}
    for reference_id, question in enumerate(test):
        for kind, query in mutations(question).items():
            if tokenize(query) == tokenize(question):
                continue
            counts = positive.setdefault(
                kind,
                {
                    "examples": 0,
                    "exact_source_recovered": 0,
                    "source_recovered": {str(t): 0 for t in THRESHOLDS},
                },
            )
            exact_ids, scores = index.match(query)
            counts["examples"] += 1
            counts["exact_source_recovered"] += reference_id in exact_ids
            for threshold in THRESHOLDS:
                counts["source_recovered"][str(threshold)] += (
                    reference_id in exact_ids or scores.get(reference_id, 0.0) >= threshold
                )

    return {
        "schema_version": 1,
        "gram_size": GRAM_SIZE,
        "train": {
            "rows": len(train),
            "sha256": train_digest,
            "exact_flags": train_exact,
            "overlap_flags": dict(train_flags),
        },
        "test": {"rows": len(test), "sha256": test_digest},
        "constructed_positive_cases": positive,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/gsm8k-audit.json"))
    args = parser.parse_args()
    report = audit(args.train, args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
