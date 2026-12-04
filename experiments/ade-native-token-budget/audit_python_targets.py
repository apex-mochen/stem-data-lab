"""Audit retained Python targets and construct an exact-budget syntax repair."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import warnings

from matched_selection import bucket, complete, padded, totals


FENCE = re.compile(r"^[ \t]*```([^\n`]*)\n(.*?)^[ \t]*```[ \t]*$", re.MULTILINE | re.DOTALL)
PYTHON_LANGUAGES = {"", "py", "python", "python3"}


def inspect_target(prompt, response, receipt):
    if not prompt.startswith("Generate an executable Python function"):
        return "out_of_scope", "other"
    mode = "body_only" if "without invoking it" in prompt[:240] else "executable"
    return python_label_status(response, receipt), mode


def python_label_status(response, receipt):
    if receipt["expected_cutoff"] or not complete(receipt):
        return "truncated_labels"
    _, closing, target = response.rpartition("</think>")
    if not closing:
        raise ValueError("complete native receipt has no thought terminator in source")
    target = target.replace("\r\n", "\n").strip()
    blocks = FENCE.findall(target)
    python_blocks = [code for language, code in blocks if language.strip().lower() in PYTHON_LANGUAGES]
    if not python_blocks:
        return "unsupported_output_format"
    if len(python_blocks) != 1 or len(blocks) != 1:
        return "ambiguous_code_block"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(python_blocks[0], mode="exec")
            compile(tree, "<retained-python-target>", "exec")
        except SyntaxError:
            return "syntax_error"
        except (ValueError, RecursionError):
            return "unsupported_output_format"
    return "syntax_ok"


def signature(row, mode):
    return row["input_tokens"], row["supervised_tokens"], padded(row), bucket(row), mode


def replace_error(parent, excluded, rows, audit, bad):
    # Restrict this repair to one reproducible syntax error. Ambiguous
    # completions are left for review. Preserve each replaced position's
    # length band and prompt variant in addition to the total budgets.
    available = defaultdict(list)
    clean = []
    for key, (status, mode) in audit.items():
        if status == "syntax_ok" and key not in excluded:
            sig = signature(rows[key], mode)
            clean.append((key, sig))
            available[sig].append(key)

    _, bad_mode = audit[bad]
    failed = signature(rows[bad], bad_mode)
    first_choices = [(key, sig) for key, sig in clean if sig[3:] == failed[3:]]
    for anchor in parent:
        status, mode = audit[anchor]
        if status != "syntax_ok":
            continue
        clean_anchor = signature(rows[anchor], mode)
        pair_totals = tuple(a + b for a, b in zip(failed[:3], clean_anchor[:3], strict=True))
        for first, sig in first_choices:
            need = tuple(a - b for a, b in zip(pair_totals, sig[:3], strict=True)) + clean_anchor[3:]
            second = next((key for key in available.get(need, ()) if key != first), None)
            if second is not None:
                replacements = {bad: first, anchor: second}
                return [replacements.get(key, key) for key in parent], {
                    "removed": [bad, anchor],
                    "added": [first, second],
                }
    return parent, None


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} does not match the frozen audit")
    return raw


def analyze(args):
    pinned = json.loads(args.receipt.read_bytes())
    selected = json.loads(verified_bytes(args.matched, pinned["two_selection_manifests_sha256"]))
    raw_rows = verified_bytes(args.rows, pinned["row_receipts_sha256"])
    rows = {row["candidate_id"]: row for row in map(json.loads, raw_rows.splitlines())}
    with args.source.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != pinned["source_sha256"]:
            raise ValueError("candidate pool changed since the native handoff")
        stream.seek(0)
        audit = {}
        for ordinal, line in enumerate(stream):
            candidate = f"openthoughts-{ordinal:04d}"
            prompt, response = json.loads(line)["conversations"]
            audit[candidate] = inspect_target(prompt["value"], response["value"], rows[candidate])
    if audit.keys() != rows.keys():
        raise ValueError("native row receipts do not cover the candidate pool")

    def counts(ids):
        return dict(sorted(Counter(audit[key][0] for key in ids).items()))

    result = {"pool": counts(audit), "seeds": {}}
    repairs = {}
    for seed, case in selected["seeds"].items():
        parent = case["matched"]
        baseline = case["baseline"]
        if pinned["matches"][seed]["exchanges"] != case["exchanges"]:
            raise ValueError(f"seed {seed} selection differs from the native audit")
        errors = [key for key in parent if audit[key][0] == "syntax_error"]
        revised, exchange = parent, None
        if len(errors) == 1:
            revised, exchange = replace_error(parent, set(parent) | set(baseline), rows, audit, errors[0])
        if exchange:
            before, after = totals(parent, rows), totals(revised, rows)
            if before != after:
                raise ValueError("syntax repair changed the matched token or marker totals")
            repairs[seed] = {
                "baseline": parent,
                "matched": revised,
                "before": before,
                "after": after,
                "exchanges": [exchange],
            }
        result["seeds"][seed] = {
            "baseline": counts(baseline),
            "matched": counts(parent),
            "syntax_repair": counts(revised),
            "exchange": exchange,
            "review": [
                {"id": key, "position": i, "status": audit[key][0], "native_row_sha256": rows[key]["native_row_sha256"]}
                for i, key in enumerate(revised)
                if audit[key][0] in {"syntax_error", "ambiguous_code_block", "unsupported_output_format"}
            ],
        }
    return result, {**selected, "seeds": repairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "rows", "matched", "receipt", "output", "selection_output"):
        parser.add_argument("--" + field.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    report, selection = analyze(args)
    for target, data in ((args.output, report), (args.selection_output, selection)):
        with target.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(data, indent=2) + "\n")
