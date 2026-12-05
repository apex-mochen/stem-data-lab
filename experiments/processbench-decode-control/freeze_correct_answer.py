"""Freeze OlympiadBench pairs with correct terminal answers in both solutions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


def freeze(replay, args):
    api, template, template_digest = replay.official_protocol(args.official)
    manifest, all_rows = replay.contextual_rows(args)
    assert manifest["template_sha256"] == template_digest
    prior_keys = {replay.normalized(all_rows[row["id"]]["problem"]) for row in manifest["rows"]}
    checked = json.loads(args.training_overlap_audit.read_bytes())
    assert checked["processbench_data_sha256"] == manifest["dataset_sha256"]
    assert all(
        not suite["benchmarks"]["processbench/olympiadbench"]["hits"]
        for suite in checked["suites"].values()
    )
    for name, expected in manifest["tokenizer_sha256"].items():
        assert replay.file_digest(args.tokenizer / name) == expected
    tokenizer = replay.load_tokenizer(args.tokenizer)
    groups = defaultdict(list)
    for row in replay.original_rows(args.data)["olympiadbench"]:
        if row["final_answer_correct"]:
            groups[replay.normalized(row["problem"])].append(row)
    seed = "processbench-olympiad-correct-terminal-paired-v1"
    used = set(prior_keys)
    grams = [replay.trigrams(key) for key in used]
    selected = []
    for key in sorted(groups, key=lambda value: replay.digest(f"{seed}:{value}".encode())):
        if replay.overlaps(key, used, grams):
            continue
        pair = []
        for valid in (True, False):
            group = [row for row in groups[key] if (row["label"] == -1) == valid]
            order = sorted(group, key=lambda row: replay.digest(f"{seed}:{row['id']}".encode()))
            for row in order:
                messages = api["prepare_input_boxed"](template, row)
                tokens = api["apply_chat_template"](tokenizer, messages)
                if len(tokens) <= replay.PROMPT_TOKEN_LIMIT:
                    pair.append({
                        "id": row["id"], "split": "olympiadbench",
                        "prompt_tokens": len(tokens), "question_sha256": replay.digest(key.encode()),
                        "prompt_token_sha256": replay.digest(replay.canonical(tokens)),
                        "partition": "development" if len(selected) < 8 else "heldout",
                    })
                    break
        if len(pair) == 2:
            selected.extend(pair)
            used.add(key)
            grams.append(replay.trigrams(key))
            if len(selected) == 32:
                break
    assert len(selected) == 32
    output = {
        **manifest, "cohort_seed": seed, "rows": selected,
        "eligibility": "OlympiadBench question pairs with correct terminal answers on both solutions",
        "parent_manifest_sha256": replay.file_digest(args.manifest),
        "full_training_overlap_audit_sha256": replay.file_digest(args.training_overlap_audit),
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay_dir", "official", "data", "manifest", "tokenizer", "training_overlap_audit", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    sys.path.insert(0, str(args.replay_dir))
    import replay

    freeze(replay, args)
