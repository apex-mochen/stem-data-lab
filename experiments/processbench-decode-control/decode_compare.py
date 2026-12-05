"""Replay fixed ProcessBench prompts with and without a finite output grammar."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import statistics
import sys
import time


ARMS = ("direct", "constrained")
PROMPT_SUFFIX = "\nReturn a single boxed integer on the first line. Judge the existing solution and stop after the box."
MAX_TOKENS = 96


def grammar(steps):
    boxes = [rf"\boxed{{{value}}}" for value in range(-1, steps)]
    return "root ::= " + " | ".join(json.dumps(box) for box in boxes)


def design(replay, args):
    api, template, template_sha = replay.official_protocol(args.official)
    manifest, records = replay.contextual_rows(args)
    assert manifest["template_sha256"] == template_sha
    rows = {row["id"]: row for row in manifest["rows"]}
    spec = {
        "manifest_sha256": replay.file_digest(args.manifest),
        "baseline_scores_sha256": None if args.no_archived else replay.file_digest(args.baseline),
        "prompt_suffix": PROMPT_SUFFIX, "max_output_tokens": MAX_TOKENS,
        "seed": 42, "temperature": 0, "model": replay.MODEL,
        "runs": [
            {"id": iid, "steps": len(records[iid]["steps"]),
             "grammar_sha256": replay.digest(grammar(len(records[iid]["steps"])).encode())}
            for iid in rows
        ],
    }
    return api, template, manifest, records, rows, spec


def run(replay, args, api, template, manifest, records, rows, spec):
    tokenizer = replay.load_tokenizer(args.tokenizer)
    for name, expected in manifest["tokenizer_sha256"].items():
        assert replay.file_digest(args.tokenizer / name) == expected
    args.output.mkdir(exist_ok=True, parents=True)
    frozen_path = args.output / "protocol.json"
    if frozen_path.exists():
        assert json.loads(frozen_path.read_bytes()) == spec
    else:
        replay.write_json(frozen_path, spec)

    def run_case(iid, index):
        expected = records[iid]
        messages = api["prepare_input_boxed"](template, expected)
        original_tokens = api["apply_chat_template"](tokenizer, messages)
        assert len(original_tokens) == rows[iid]["prompt_tokens"]
        assert replay.digest(replay.canonical(original_tokens)) == rows[iid]["prompt_token_sha256"]
        messages[-1]["content"] += PROMPT_SUFFIX
        tokens = api["apply_chat_template"](tokenizer, messages)
        assert len(tokens) > len(original_tokens)
        count = len(expected["steps"])
        base_request = {
            "prompt": tokens, "temperature": 0, "seed": 42, "n_predict": MAX_TOKENS,
            "cache_prompt": False, "repeat_penalty": 1.0, "stream": False,
        }
        summary = []
        for arm in (ARMS if index % 2 == 0 else reversed(ARMS)):
            payload = dict(base_request)
            if arm == "constrained":
                payload["grammar"] = grammar(count)
            request_sha = replay.digest(replay.canonical(payload))
            target = args.output / arm / f"{iid}.json"
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                saved = json.loads(target.read_bytes())
                assert saved["request_sha256"] == request_sha
                continue
            now = time.perf_counter()
            reply = replay.post(args.server, "completion", payload)
            elapsed = time.perf_counter() - now
            assert reply["model"] == replay.MODEL and not reply["truncated"]
            assert reply["tokens_evaluated"] == len(tokens)
            generation = reply["generation_settings"]
            assert generation["n_predict"] == MAX_TOKENS and generation["temperature"] == 0 and generation["seed"] == 42
            if arm == "constrained":
                assert reply["content"] in {rf"\boxed{{{value}}}" for value in range(-1, count)}
            receipt = {
                "id": iid, "arm": arm, "request_sha256": request_sha, "prompt_tokens": len(tokens),
                "prompt_token_sha256": replay.digest(replay.canonical(tokens)),
                "response": reply["content"], "generated_tokens": reply["tokens_predicted"],
                "stop_type": reply["stop_type"], "timings": reply["timings"], "wall_seconds": elapsed,
            }
            temporary = target.with_suffix(".tmp")
            replay.write_json(temporary, receipt)
            temporary.replace(target)
            summary.append((arm, receipt["generated_tokens"]))
        return iid, summary

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(run_case, iid, i) for i, iid in enumerate(rows)]
        for task in as_completed(tasks):
            print(*task.result(), flush=True)


def score(replay, args, api, records, rows, spec):
    assert json.loads((args.output / "protocol.json").read_bytes()) == spec
    arms = {}
    if not args.no_archived:
        archived = json.loads(args.baseline.read_bytes())["records"]
        assert [row["id"] for row in archived] == list(rows)
        arms["archived_original"] = archived
    receipts = {}
    for arm in ARMS:
        evaluated = []
        for iid, row in rows.items():
            receipt = json.loads((args.output / arm / f"{iid}.json").read_bytes())
            assert receipt["id"] == iid and receipt["arm"] == arm
            receipts[arm, iid] = receipt
            raw = receipt["response"]
            prediction, error = replay.local_parse(raw)
            if arm == "constrained":
                assert raw in {rf"\boxed{{{value}}}" for value in range(-1, len(records[iid]["steps"]))}
            try:
                official = int(api["extract_answer"](raw))
            except (ValueError, TypeError):
                official = None
            assert prediction == official
            if prediction is not None and not -1 <= prediction < len(records[iid]["steps"]):
                error = "out_of_range"
            expected = records[iid]["label"]
            evaluated.append({
                **row, "label": expected, "prediction": prediction, "match": prediction == expected,
                "answer_correct": records[iid]["final_answer_correct"], "error_kind": error,
                "generated_tokens": receipt["generated_tokens"], "stop_type": receipt["stop_type"],
                "wall_seconds": receipt["wall_seconds"],
            })
        arms[arm] = evaluated
    for iid in rows:
        assert receipts["direct", iid]["prompt_token_sha256"] == receipts["constrained", iid]["prompt_token_sha256"]
    metrics = {}
    for arm, items in arms.items():
        metrics[arm] = {}
        for partition in ("development", "heldout", "overall"):
            selected = [row for row in items if partition == "overall" or row["partition"] == partition]
            metrics[arm][partition] = {
                **replay.verified_group(selected, api), **replay.paired_results(selected),
                "median_generated_tokens": statistics.median(row["generated_tokens"] for row in selected),
                "mean_generated_tokens": statistics.mean(row["generated_tokens"] for row in selected),
                "completion_limits": sum(row["stop_type"] == "limit" for row in selected),
            }
    heldout = [iid for iid, row in rows.items() if row["partition"] == "heldout"]
    by_arm = {arm: {row["id"]: row for row in arms[arm]} for arm in ARMS}
    paired = {}
    for iid in heldout:
        key = rows[iid]["question_sha256"]
        direct, constrained = (by_arm[arm][iid]["match"] for arm in ARMS)
        paired.setdefault(key, []).append(int(constrained) - int(direct))
    values = [sum(pair) / len(pair) for pair in paired.values()]
    rng = random.Random(42)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000))
    coverage = {
        split: {"source_rows": len(source), "correct_answer_with_step_error": sum(
            row["final_answer_correct"] and row["label"] >= 0 for row in source
        )}
        for split, source in replay.original_rows(args.data).items()
    }
    behavior = {}
    for partition in ("development", "heldout"):
        ids = [iid for iid, row in rows.items() if row["partition"] == partition]
        repaired_format = []
        for iid in ids:
            direct = by_arm["direct"][iid]
            if direct["prediction"] is None or direct["error_kind"] == "out_of_range":
                repaired_format.append(by_arm["constrained"][iid])
        constrained = [by_arm["constrained"][iid] for iid in ids]
        behavior[partition] = {
            "constrained_predictions": {
                "all_correct": sum(row["prediction"] == -1 for row in constrained),
                "first_step": sum(row["prediction"] == 0 for row in constrained),
                "later_step": sum(row["prediction"] > 0 for row in constrained),
            },
            "direct_invalid": len(repaired_format),
            "correct_after_format_repair": sum(row["match"] for row in repaired_format),
            "wrong_after_format_repair": [row["id"] for row in repaired_format if not row["match"]],
            "constant_first_step_correct": sum(row["label"] == 0 for row in constrained),
            "constant_all_correct_correct": sum(row["label"] == -1 for row in constrained),
        }
    result = {"metrics": metrics, "records": arms, "heldout_paired_accuracy_delta": statistics.mean(values),
              "heldout_paired_bootstrap_95": [samples[249], samples[9749]], "behavior": behavior,
              "coverage_in_official_data": coverage}
    replay.write_json(args.output / "summary.json", result)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "score"))
    for field in ("replay_dir", "official", "data", "manifest", "baseline", "output"):
        parser.add_argument(field, type=lambda value: Path(value).resolve())
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:19088")
    parser.add_argument("--no-archived", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.replay_dir))
    import replay

    api, template, manifest, records, rows, spec = design(replay, args)
    if args.action == "run":
        run(replay, args, api, template, manifest, records, rows, spec)
    else:
        score(replay, args, api, records, rows, spec)
