"""Measure the selection cost of excluding verified bad calculator observations."""

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def declared(path):
    return json.loads(normalized(path))


def audit(pool, verifier):
    results = {}
    for case in pool:
        results[case["id"]] = [
            (step["turn"], verifier(step["argument"], step.get("feedback"))["status"])
            for step in case["steps"] if step.get("action") == "CALC"
        ]
    return results


def optimize(features, reference, prior, blocked, ids):
    matrix = [features[key] for key in reference]
    totals = [reference[key] for key in reference]
    size = len(ids)
    membership = set(prior)
    costs = [(0 if i in membership else size * len(prior) + 1) + i for i in range(size)]
    allowed = [int(item not in blocked) for item in ids]
    result = milp(costs, integrality=np.ones(size), bounds=Bounds(0, allowed),
                  constraints=LinearConstraint(matrix, totals, totals),
                  options={"mip_rel_gap": 0.0, "time_limit": 30.0})
    if result.status == 2:
        return "infeasible", None
    if result.status == 1:
        return "time_limit", None
    if not result.success or result.x is None or result.mip_gap != 0:
        raise RuntimeError(result.message)
    optimum = {index for index, chosen in enumerate(result.x) if chosen > 0.5}
    ordered = [index for index in prior if index in optimum]
    ordered.extend(sorted(optimum - membership))
    assert not {ids[i] for i in ordered} & blocked
    assert {name: sum(values[i] for i in ordered) for name, values in features.items()} == reference
    return "optimal", ordered


def run(args):
    import torch

    torch.set_num_threads(4)
    sys.path[:0] = [str(args.prepare), str(args.ade), str(args.ade / "third_party/llamafactory/src"), str(args.curation)]
    from curation_lab.calculator_feedback import verify_calculator_feedback
    from prepare import SYSTEM, as_json, assistant_work, digest, engine_bind, padded_length, tokenized_rows, trace_signals

    snapshot = declared(args.receipt)
    published = declared(args.budget)
    old_cases = declared(args.arithmetic / "arithmetic-pairs.json")
    previous = {row["id"]: row for row in declared(args.decisions)}
    raw = normalized(args.rollouts)
    assert digest(raw) == snapshot["source_rollout_sha256"]
    all_cases = [json.loads(line) for line in raw.splitlines() if line.strip()]
    pool = [case for case in all_cases if case["final"] is not None]
    ids = [case["id"] for case in pool]
    assert len(set(ids)) == len(ids)
    prior = [ids.index(case_id) for case_id in published["results"]["published"]["case_ids"]]
    assert [ids[i] for i in prior] == snapshot["arms"]["trace_quality"]["case_ids"]
    with (args.model / "model.safetensors").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == snapshot["model"]["weight_sha256"]
    rows = [{"conversations": [{"from": "user", "value": case["question"]},
                               {"from": "assistant", "value": assistant_work(case)}]} for case in pool]
    pool_bytes = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    assert digest(pool_bytes) == published["pool_sha256"] == snapshot["pool_sha256"]
    counts = list(tokenized_rows(rows, args.model))
    assert [counts[i][2] for i in prior] == snapshot["arms"]["trace_quality"]["tokenized_row_sha256"]
    clean = audit(pool, verify_calculator_feedback)
    clean_blocked = {cid for cid, observations in clean.items() if any(status == "mismatch" for _, status in observations)}
    assert not clean_blocked
    candidates = {}
    prior_ids = {ids[i] for i in prior}
    by_case = {case["id"]: case for case in pool}
    for pair in old_cases["pairs"]:
        identity = previous[pair["step_id"]]
        cid = identity["case_id"]
        if cid in prior_ids:
            assert cid.startswith("gsm8k-train:") and identity["rollouts_sha256"] == digest(raw)
            matches = [step for step in by_case[cid]["steps"] if step["turn"] == identity["turn"]]
            step, = matches
            assert step["argument"] == pair["expression"] and step.get("observed") == pair["original"]
            candidates[cid] = (identity["turn"], pair["perturbed"])
    features = {
        "rows": [1] * len(pool), "input_tokens": [row[0] for row in counts],
        "supervised_tokens": [row[1] for row in counts], "padded_tokens": [padded_length(row[0]) for row in counts],
        "incorrect_finals": [int(not case["correct"]) for case in pool],
        "calculator_rows": [int(any(step.get("action") == "CALC" for step in case["steps"])) for case in pool],
        "trace_penalty": [trace_signals(case) for case in pool],
    }
    reference = {name: sum(values[i] for i in prior) for name, values in features.items()}
    assert reference == published["constraints"]
    args.output.mkdir(parents=True)
    path = (args.output / "pool.jsonl").resolve()
    path.write_bytes(pool_bytes)
    config = {"data": {"fixed_training_data": str(path), "fixed_training_data_sha256": digest(pool_bytes),
                       "pool_size": len(pool), "dataset_name": "matched"}, "base_model": str(args.model),
              "select_size": len(prior), "judge_enrichment": {"enabled": False},
              "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}}}
    real_receipt = engine_bind(args, config, "clean", prior, rows)
    assert real_receipt["selected-examples.json"] == published["results"]["published"]["training_data_sha256"]
    comparisons = {}
    for changed in [*[set([cid]) for cid in sorted(candidates)], set(candidates)]:
        probe = copy.deepcopy(pool)
        for case in probe:
            if case["id"] in changed:
                turn, observed = candidates[case["id"]]
                step = next(item for item in case["steps"] if item["turn"] == turn)
                step["feedback"] = f"Calculator result: {observed}. Continue."
        verdicts = audit(probe, verify_calculator_feedback)
        blocked = {cid for cid, observations in verdicts.items() if any(status == "mismatch" for _, status in observations)}
        assert blocked == changed
        assert [assistant_work(case) for case in probe] == [row["conversations"][1]["value"] for row in rows]
        status, selected = optimize(features, reference, prior, blocked, ids)
        label = next(iter(changed)).replace(":", "-") if len(changed) == 1 else "all-audited-selected"
        report = {"status": status, "blocked_ids": sorted(blocked)}
        if selected is not None:
            receipt = engine_bind(args, config, label, selected, rows)
            report.update({"added": [ids[i] for i in selected if i not in prior],
                           "removed": [ids[i] for i in prior if i not in selected],
                           "selected_ids": [ids[i] for i in selected], "delivery_sha256": receipt["selected-examples.json"]})
        comparisons[label] = report
        print(label, status, len(report.get("added", [])), flush=True)
    payload = {
        "rollouts_sha256": digest(raw), "pool_sha256": digest(pool_bytes), "ade_revision": args.ade_revision,
        "budget_reference_sha256": digest(normalized(args.budget)), "selected_pack_sha256": real_receipt["selected-examples.json"],
        "budgets": reference, "real_pool_rows": len(pool), "real_feedback_counts": dict(Counter(
            status for observations in clean.values() for _, status in observations)),
        "controlled_scope": "change displayed feedback only, keep recorded calculator output and pool bytes fixed",
        "comparisons": comparisons,
    }
    (args.output / "guard-replay.json").write_bytes(as_json(payload))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepare", "ade", "curation", "model", "receipt", "budget", "arithmetic", "decisions", "rollouts", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--ade-revision", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
