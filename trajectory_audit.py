"""Audit observable arithmetic actions in annotated GSM8K solutions."""

import argparse
import ast
import hashlib
import json
import operator
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

SOURCE_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
SPLIT_DIGESTS = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
TAG = re.compile(r"<<([^<>\r\n]+)>>")
NUMBER = re.compile(r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
GROUPED_INTEGER = re.compile(r"(?<![0-9.])[0-9]{1,3}(?:,[0-9]{3})+(?![0-9,])")
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _compute(node, expression):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(expression, node)
        if NUMBER.fullmatch(literal):
            return Fraction(literal)
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](_compute(node.left, expression), _compute(node.right, expression))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_compute(node.operand, expression)
    raise ValueError("unsupported arithmetic")


def evaluate_expression(expression):
    """Return the exact value and structural signature of a bounded expression."""
    if len(expression) > 160:
        raise ValueError("arithmetic expression exceeds 160 characters")
    expression = GROUPED_INTEGER.sub(lambda match: match[0].replace(",", ""), expression.strip())
    if "," in expression:
        raise ValueError("unsupported arithmetic separator")
    node = ast.parse(expression, mode="eval").body
    return _compute(node, expression), ast.dump(node)


def _check_action(annotation, verified):
    expression, sep, claimed = annotation.rpartition("=")
    claimed = claimed.strip()
    if not sep or not NUMBER.fullmatch(claimed) or len(annotation) > 160:
        return "unsupported", None
    try:
        result, signature = evaluate_expression(expression)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return "unsupported", None
    if result != Fraction(claimed.replace(",", "")):
        return "incorrect", str(result)
    if signature in verified:
        return "repeated_verified_action", str(result)
    verified.add(signature)
    return "new_verified_action", str(result)


def audit_record(row, *, split, ordinal, source_sha256):
    question = row["question"]
    solution, separator, final = row["answer"].rpartition("\n#### ")
    if not separator:
        solution = row["answer"]
    case_id = hashlib.sha256(question.encode()).hexdigest()
    verified = set()
    steps = []
    for tag in TAG.finditer(solution):
        outcome, computed = _check_action(tag[1], verified)
        steps.append(
            {"span": list(tag.span()), "annotation": tag[1], "verdict": outcome, "exact_result": computed}
        )
    return {
        "id": f"gsm8k:{case_id}",
        "domain": "math/gsm8k",
        "source": {"revision": SOURCE_REVISION, "sha256": source_sha256, "split": split, "row": ordinal},
        "question": question,
        "answer": row["answer"],
        "final_annotation": final if NUMBER.fullmatch(final) else None,
        "steps": steps,
    }


def summarize(cases):
    cohorts = defaultdict(Counter)
    for case in cases:
        steps = case["steps"]
        bucket = "0" if not steps else "1-2" if len(steps) <= 2 else "3+"
        counts = cohorts[bucket]
        counts["rows"] += 1
        counts["rows_without_numeric_final_annotation"] += case["final_annotation"] is None
        counts.update(step["verdict"] for step in steps)
    return dict(cohorts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--split", required=True, choices=SPLIT_DIGESTS)
    parser.add_argument("--output", required=True, type=Path, help="write detailed JSONL cases")
    args = parser.parse_args()
    source = args.input.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != SPLIT_DIGESTS[args.split]:
        parser.error(f"expected original GSM8K {args.split} bytes for revision {SOURCE_REVISION}")
    cases = [
        audit_record(json.loads(line), split=args.split, ordinal=i, source_sha256=digest)
        for i, line in enumerate(source.splitlines())
    ]
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for case in cases:
            output.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(json.dumps({"source_sha256": digest, "cohorts_by_action_count": summarize(cases)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
