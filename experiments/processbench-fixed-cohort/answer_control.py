"""Replay a locked judge on solutions that all reach the correct final answer."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import index_ablation as ablation
from replay import SPLITS, canonical, contextual_rows, digest, file_digest, normalized, official_protocol
from replay import load_tokenizer, original_rows, overlaps, paired_results, training_inventory, trigrams, verified_group


SEED = "processbench-correct-final-20261205"
PROMPT_LIMIT = 4000
UNPAIRED_PER_CLASS = 8


def rank(key):
    return digest(f"{SEED}:{key}".encode())


def freeze(args):
    original, parent_rows = contextual_rows(argparse.Namespace(data=args.data, manifest=args.original))
    training_keys, receipts = training_inventory(args.training_source)
    prior_audit = json.loads((args.original.parent / "overlap-audit.json").read_bytes())
    if (len(training_keys) != prior_audit["training_unique_questions"]
            or receipts != prior_audit["training_sources"]):
        raise ValueError("Expected the four frozen training sources")
    blocked = {normalized(parent_rows[row["id"]]["problem"]) for row in original["rows"]}
    blocked.update(training_keys)
    grams = [trigrams(key) for key in blocked]
    api, template, template_sha = official_protocol(args.official)
    if template_sha != original["template_sha256"]:
        raise ValueError("Official prompt changed")
    tokenizer = load_tokenizer(args.tokenizer)
    if any(file_digest(args.tokenizer / name) != value for name, value in original["tokenizer_sha256"].items()):
        raise ValueError("Tokenizer changed")
    groups = {}
    for split, rows in original_rows(args.data).items():
        by_question = defaultdict(list)
        for row in rows:
            if row["final_answer_correct"]:
                by_question[normalized(row["problem"])].append(row)
        groups[split] = by_question

    selected = []

    def eligible(split, key):
        candidates = []
        if overlaps(key, blocked, grams):
            return candidates
        for row in sorted(groups[split][key], key=lambda row: rank(row["id"])):
            prompt = api["prepare_input_boxed"](template, row)
            prompt[-1]["content"] += ablation.INDEX_SUFFIX
            tokens = api["apply_chat_template"](tokenizer, prompt)
            if len(tokens) <= PROMPT_LIMIT:
                candidates.append({"id": row["id"], "split": split,
                                   "question_sha256": digest(key.encode()),
                                   "gold": row["label"], "steps": len(row["steps"]),
                                   "token_sha256": digest(canonical(tokens)), "partition": "answer_control"})
        return candidates

    def include(key, items, stratum):
        selected.extend({**row, "stratum": stratum} for row in items)
        blocked.add(key)
        grams.append(trigrams(key))

    for split, by_question in groups.items():
        for key in sorted(by_question, key=rank):
            if len({row["label"] == -1 for row in by_question[key]}) != 2:
                continue
            cases = eligible(split, key)
            correct = next((row for row in cases if row["gold"] == -1), None)
            erroneous = next((row for row in cases if row["gold"] >= 0), None)
            if correct and erroneous:
                include(key, [correct, erroneous], "paired")

    for split, by_question in groups.items():
        counts = {True: 0, False: 0}
        for key in sorted(by_question, key=rank):
            labels = {row["label"] == -1 for row in by_question[key]}
            if len(labels) != 1:
                continue
            correct = next(iter(labels))
            if counts[correct] == UNPAIRED_PER_CLASS:
                continue
            cases = eligible(split, key)
            if cases:
                include(key, cases[:1], "unpaired")
                counts[correct] += 1
            if min(counts.values()) == UNPAIRED_PER_CLASS:
                break
    ablation.write_json(args.manifest, {**original, "cohort_seed": SEED, "rows": selected,
                                       "original_cohort_sha256": ablation.text_digest(args.original),
                                       "training_unique_questions": len(training_keys),
                                       "training_sources": receipts})


def run(args):
    manifest, rows = contextual_rows(args)
    lock = json.loads(args.lock.read_bytes())
    method = lock["selected"]
    if method != "index_grammar" or lock["manifest_sha256"] != manifest["original_cohort_sha256"]:
        raise ValueError("Expected the previously frozen index-grammar rule")
    if lock["ablation_code_sha256"] != ablation.text_digest(Path(ablation.__file__)):
        raise ValueError("Locked judge implementation changed")
    identity = {
        "cohort_sha256": ablation.text_digest(args.manifest),
        "judge_lock_sha256": ablation.text_digest(args.lock),
    }
    api, template, template_sha = official_protocol(args.official)
    if template_sha != manifest["template_sha256"]:
        raise ValueError("Official prompt changed")
    cases = manifest["rows"]
    calls = {}
    if args.raw.exists():
        journal = json.loads(args.raw.read_bytes())
        if journal["identity"] != identity:
            raise ValueError("Mismatched answer-control response journal")
        calls = journal["responses"]

    if not args.replay_only:
        tokenizer = load_tokenizer(args.tokenizer)
        if any(file_digest(args.tokenizer / name) != value for name, value in manifest["tokenizer_sha256"].items()):
            raise ValueError("Tokenizer changed")
        with ThreadPoolExecutor(max_workers=2) as pool:
            work = {case["id"]: pool.submit(ablation.generate_case, args, method, rows[case["id"]], api, template, tokenizer)
                    for case in cases if case["id"] not in calls}
            for case_id, result in work.items():
                calls[case_id] = result.result()
                partial = args.raw.with_suffix(".tmp")
                ablation.write_json(partial, {"identity": identity, "responses": calls})
                partial.replace(args.raw)
                print(case_id, flush=True)

    if set(calls) != {case["id"] for case in cases}:
        raise ValueError("Response IDs differ from the frozen cohort")
    results = []
    for case in cases:
        row = rows[case["id"]]
        recorded = calls[case["id"]]
        expected_grammar = ablation.grammar([f"\\boxed{{{i}}}" for i in [-1, *range(len(row["steps"]))]])
        if (not row["final_answer_correct"] or row["label"] != case["gold"] or len(recorded) != 1
                or recorded[0]["token_sha256"] != case["token_sha256"]
                or recorded[0]["grammar_sha256"] != digest(expected_grammar.encode())):
            raise ValueError(f"Prompt, grammar or expected label changed for {case['id']}")
        results.append(ablation.summarize(case, row, method, recorded, api))
    report = {}
    for stratum in ("paired", "unpaired"):
        group = [row for row in results if row["stratum"] == stratum]
        metrics = verified_group(group, api)
        triggered = [row for row in group if row["prediction"] is not None and row["prediction"] >= 0]
        false_flags = sum(row["label"] == -1 for row in triggered)
        report[stratum] = {"metrics": metrics, "flagged": len(triggered), "false_flags": false_flags,
                           "wrong_step": sum(row["label"] >= 0 and not row["match"] for row in triggered),
                           "split_counts": {split: sum(row["split"] == split for row in group) for split in SPLITS}}
        if stratum == "paired":
            report[stratum]["pairs"] = paired_results(group)
    ablation.write_json(args.scores, {"identity": identity, "report": report, "records": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    for param in ("original", "data", "official", "tokenizer", "manifest", "lock", "raw", "scores"):
        parser.add_argument(f"--{param}", type=Path)
    parser.add_argument("--training-source", action="append", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:19087")
    parser.add_argument("--replay-only", action="store_true")
    options = parser.parse_args()
    {"freeze": freeze, "run": run}[options.action](options)
