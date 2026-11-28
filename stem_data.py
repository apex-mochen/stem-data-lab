"""Generate and audit repeatable arithmetic training corpora."""

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


OPERATORS = "+-*"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Example:
    op: str
    a: int
    b: int
    answer: int

    @property
    def group(self):
        return f"{self.op}:{min(self.a, self.b)}:{max(self.a, self.b)}"

    @property
    def difficulty(self):
        size = max(self.a, self.b)
        if size < 10:
            return "easy"
        return "medium" if size < 20 else "hard"

    @property
    def prompt(self):
        return f"{self.a:02d}{self.op}{self.b:02d}="

    @property
    def sequence(self):
        return f"{self.prompt}{self.answer:03d}"

    def verified(self):
        if (
            self.op not in OPERATORS
            or len(self.op) != 1
            or not (0 <= self.a <= 31 and 0 <= self.b <= 31)
        ):
            return False
        if self.op == "+":
            expected = self.a + self.b
        elif self.op == "-":
            expected = self.a - self.b
        else:
            expected = self.a * self.b
        return 0 <= self.answer <= 999 and self.answer == expected


def held_out(group, split_seed):
    digest = hashlib.sha256(f"{split_seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 5 == 0


def generate(split_seed):
    for op in OPERATORS:
        for a in range(32):
            for b in range(a + 1):
                answer = {"+": a + b, "-": a - b, "*": a * b}[op]
                clean = Example(op, a, b, answer)
                yield held_out(clean.group, split_seed), clean


def curate(rows, evaluation):
    eval_groups = {row.group for row in evaluation}
    raw = [row for row in rows if row.group not in eval_groups]
    verified = [row for row in raw if row.verified()]
    representatives = {}
    for row in verified:
        representatives.setdefault(row.group, row)
    return {"raw": raw, "verified": verified, "dedup": list(representatives.values())}


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(asdict(row), sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [Example(**json.loads(line)) for line in source if line.strip()]


def build(output_dir, seed=17):
    rng = random.Random(seed)
    observed = []
    evaluation = []
    injected = []
    for is_held_out, clean in generate(seed):
        if is_held_out:
            evaluation.append(clean)
            if len(injected) < 60:
                injected.append(clean)
            continue
        repeats = {"easy": 9, "medium": 4, "hard": 1}[clean.difficulty]
        for replica in range(repeats):
            # Keep one correct representative per group, then inject label noise.
            answer = clean.answer
            if replica and rng.random() < 0.35:
                answer = (answer + rng.randint(1, 9)) % 1000
            a, b = clean.a, clean.b
            if clean.op != "-" and replica % 2:
                a, b = b, a
            observed.append(Example(clean.op, a, b, answer))
    observed.extend(injected)
    rng.shuffle(observed)
    recipes = curate(observed, evaluation)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "observed_rows": len(observed),
        "heldout_overlaps_removed": len(observed) - len(recipes["raw"]),
        "evaluation_rows": len(evaluation),
        "files": {},
    }
    for name, rows in {**recipes, "evaluation": evaluation}.items():
        report["files"][name] = {
            "rows": len(rows),
            "unique_groups": len({row.group for row in rows}),
            "invalid_answers": sum(not row.verified() for row in rows),
            "difficulty_counts": dict(Counter(row.difficulty for row in rows)),
            "sha256": write_jsonl(output_dir / f"{name}.jsonl", rows),
        }
    (output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/data"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.seed), indent=2))
