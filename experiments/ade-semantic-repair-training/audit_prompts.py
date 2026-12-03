"""Compute paired prompt sensitivity and a conservative formatting diagnostic."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
from statistics import mean

from analyze import estimate
from math_scoring import NUMBER, auxiliary_answer, parsed_answer
from prepare import ARMS, sha, wire

MODES = ("direct", "reasoned")
METHODS = ("correct", "auxiliary_correct", "recovered_correct")
BOX = re.compile(rf"\\boxed\{{\s*({NUMBER})\s*\}}")
NUMBER_SPAN = re.compile(rf"(?<![\w.,+-])({NUMBER})(?!\w|[.,]\d)")
CONCLUSION = re.compile(r"^(?:\*\*)?(?:so\b|thus\b|hence\b|therefore\b|in conclusion\b|"
                        r"the (?:final )?answer\b)", re.IGNORECASE)


def recover(completion, terminated):
    """Accept an exact marker, or a single final value in completed output."""
    for name, parser in (("strict", parsed_answer), ("explicit_alternate", auxiliary_answer)):
        value = parser(completion)
        if value is not None:
            return value, name
    if not terminated:
        return None, "cap"
    lines = completion.strip().splitlines()
    if not lines:
        return None, "empty"
    final = lines[-1].strip()
    if "?" in final or re.search(r"\b(?:not|approximately|about|either|or)\b", final, re.IGNORECASE):
        return None, "ambiguous"
    boxed = BOX.findall(final)
    if len(boxed) == 1:
        tokens, method = boxed, "terminal_box"
    elif not boxed and CONCLUSION.match(final) and "=" not in final:
        tokens, method = NUMBER_SPAN.findall(final), "terminal_sentence"
    else:
        return None, "no_final"
    if len(tokens) == 1:
        try:
            return str(Fraction(tokens[0].replace(",", ""))), method
        except (ValueError, ZeroDivisionError):
            pass
    return None, "ambiguous"


def load(path):
    summary = json.loads((path / "summary.json").read_bytes())
    outputs = {}
    for run in summary["runs"]:
        for mode in MODES:
            key = run["arm"], run["seed"], mode
            payload = (path / f"{key[0]}-{key[1]}-{key[2]}.json").read_bytes()
            assert sha(payload) == run["modes"][mode]["predictions_sha256"] and key not in outputs
            records = json.loads(payload)
            assert len(records) == 128
            assert len({row["source_row"] for row in records}) == 128
            for record in records:
                pred, route = recover(record["generated"], record["terminated"])
                record.update(recovered_prediction=pred, recovery_route=route, recovered_correct=pred == record["answer"])
                exact = parsed_answer(record["generated"])
                assert exact == record["prediction"] and (exact == record["answer"]) == record["correct"]
            outputs[key] = records
    return summary, outputs


def metrics(rows):
    return {**{field: sum(row[field] for row in rows) for field in METHODS},
            "unparsed": sum(row["prediction"] is None for row in rows),
            "unparsed_after_recovery": sum(row["recovered_prediction"] is None for row in rows),
            "cap_exhausted": sum(not row["terminated"] for row in rows),
            "prefix_48_correct": sum(row["prefix_48_correct"] for row in rows),
            "mean_tokens": mean(row["completion_tokens"] for row in rows),
            "routes": dict(Counter(row["recovery_route"] for row in rows))}


def encode_predictions(outputs):
    return b"".join(
        (json.dumps({"arm": arm, "seed": seed, "mode": mode, **row}, ensure_ascii=False, sort_keys=True) + "\n").encode()
        for (arm, seed, mode), rows in outputs.items() for row in rows
    )


def per_question(outputs, seeds, metric, cells):
    values = []
    for index in range(128):
        differences = []
        identities = set()
        for seed in seeds:
            effect = 0
            for arm, mode, sign in cells:
                item = outputs[arm, None if arm == "base" else seed, mode][index]
                identities.add((item["source_row"], item["answer"]))
                effect += sign * item[metric]
            differences.append(effect * 100)
        assert len(identities) == 1
        values.append(mean(differences))
    return estimate(values)


def run(args):
    summary, outputs = load(args.first)
    repeat, repeat_outputs = load(args.repeat)
    prior = json.loads(args.previous_summary.read_bytes())
    seeds = summary["seeds"]
    expected = {(arm, seed, mode) for arm in ARMS for seed in seeds for mode in MODES}
    assert set(outputs) == expected | {("base", None, mode) for mode in MODES}
    repeat_seed, = repeat["seeds"]
    assert set(repeat_outputs) == {(arm, repeat_seed, mode) for arm in ARMS for mode in MODES}
    for field in ("model", "holdout_sha256", "training_pack_receipt_sha256", "target_tokens_sha256"):
        assert summary[field] == repeat[field] == prior[field]
    for field in ("prompt_token_digests", "audit_cap", "audit_batch_size"):
        assert summary[field] == repeat[field]
    train = {(item["arm"], item["seed"]): item["training"] for item in summary["runs"]}
    for item in prior["runs"] + repeat["runs"]:
        training = item["training"]
        if training is None:
            continue
        actual = train[item["arm"], item["seed"]]
        for field in ("schedule_sha256", "initial_adapter_sha256", "final_adapter_sha256", "per_step_supervised_tokens"):
            assert training[field] == actual[field]

    exact_matches = 0
    for key, rows in repeat_outputs.items():
        exact_matches += sum(a == b for a, b in zip(outputs[key], rows, strict=True))
    per_run = [{"arm": key[0], "seed": key[1], "mode": key[2], **metrics(rows)} for key, rows in outputs.items()]
    estimates = {}
    for name in METHODS:
        within_prompt = {}
        for mode in MODES:
            for control in ("original", "perturbed"):
                within_prompt[f"{mode}:repair_minus_{control}"] = per_question(
                    outputs, seeds, name, [("repair", mode, 1), (control, mode, -1)],
                )
        title = "prompt_interaction:repair_minus_original"
        within_prompt[title] = per_question(outputs, seeds, name, [
            ("repair", "reasoned", 1), ("original", "reasoned", -1),
            ("repair", "direct", -1), ("original", "direct", 1),
        ])
        estimates[name] = within_prompt
    report = {"prompt_summary": summary, "repeat_summary": repeat,
              "matched_historical_adapter_hashes": len(expected) // len(MODES),
              "repeat_exact_rows_including_text": exact_matches,
              "repeat_rows": len(repeat_outputs) * 128, "metrics": per_run, "paired_effects_pp": estimates}

    prediction_bytes = encode_predictions(outputs)
    report["predictions_sha256"] = sha(prediction_bytes)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "prompt-results.json").write_bytes(wire(report))
    (args.output / "prompt-predictions.jsonl").write_bytes(prediction_bytes)
    print(json.dumps({"repeat_exact": exact_matches, "per_run": per_run, "effects": estimates}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "repeat", "previous_summary", "output"):
        parser.add_argument(arg, type=Path)
    run(parser.parse_args())
