"""Replay frozen ADE selection constraints with a pinned, independently collected refill."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def normalized(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def read(path):
    return json.loads(normalized(path))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(args):
    import torch

    torch.set_num_threads(4)
    match = args.stem / "experiments/ade-matched-llamafactory"
    sys.path[:0] = [str(match), str(args.ade), str(args.ade / "third_party/llamafactory/src"), str(args.curation),
                   str(args.stem / "experiments/ade-linux-delivery")]
    from arithmetic_guard_replay import audit, optimize
    from curation_lab.calculator_feedback import verify_calculator_feedback
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release
    from handoff_integrity_replay import materialized_training_inputs
    from prepare import SYSTEM, as_json, assistant_work, engine_bind, padded_length, tokenized_rows, trace_signals

    snapshot = read(match / "data-receipt.json")
    predecessor = read(match / "arithmetic-guard-results.json")
    existing_src = args.stem / "experiments/ade-trajectory-selection/train-rollouts.jsonl"
    original_bytes = normalized(existing_src)
    collection = read(args.capture / "refill-collection.json")
    frozen = normalized(args.capture / "refill-source.json")
    incoming = normalized(args.capture / "refill-rollouts.jsonl")
    assert sha(incoming) == collection["rollouts_sha256"] and sha(frozen) == collection["source_manifest_sha256"]
    assert sha(original_bytes) == snapshot["source_rollout_sha256"] == predecessor["rollouts_sha256"]
    assert collection["old_rollouts_sha256"] == sha(original_bytes)
    assert list(collection["source_rows"]) == read(args.capture / "refill-source.json")["source_rows"]
    original = [json.loads(line) for line in original_bytes.splitlines()]
    additions = [json.loads(line) for line in incoming.splitlines()]
    assert [row["source_row"] for row in additions] == collection["source_rows"]
    assert {row["source_row"] for row in additions}.isdisjoint(row["source_row"] for row in original)
    assert len({row["question"] for row in additions}) == len(additions)
    assert {row["question"] for row in additions}.isdisjoint(row["question"] for row in original)
    assert [row["id"] for row in additions] == [f"gsm8k-train:{i}" for i in collection["source_rows"]]
    assert len({row["id"] for row in original + additions}) == len(original) + len(additions)
    with (args.model / "model.safetensors").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == snapshot["model"]["weight_sha256"]

    old_pool = [row for row in original if row["final"] is not None]
    reference_ids = snapshot["arms"]["trace_quality"]["case_ids"]
    new_audit = audit(additions, verify_calculator_feedback)
    admitted, gate = [], Counter()
    for position, item in enumerate(additions, 1):
        if item["final"] is None:
            gate["missing_final"] += 1
        elif any(flag != "match" for _, flag in new_audit[item["id"]]):
            gate["unverified_calculator_feedback"] += 1
        else:
            admitted.append((position, item))
            gate["admitted"] += 1
    pool = old_pool + [row for _, row in admitted]
    ids = [row["id"] for row in pool]
    old_count = len(old_pool)
    prior = [ids.index(item) for item in reference_ids]
    assert all(i < old_count for i in prior)
    rows = [{"conversations": [{"from": "user", "value": case["question"]},
                               {"from": "assistant", "value": assistant_work(case)}]} for case in pool]
    wire = [json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows]
    assert sha("".join(wire[:old_count]).encode()) == predecessor["pool_sha256"]
    counts = list(tokenized_rows(rows, args.model))
    assert [counts[i][2] for i in prior] == snapshot["arms"]["trace_quality"]["tokenized_row_sha256"]
    features = {
        "rows": [1] * len(pool), "input_tokens": [item[0] for item in counts],
        "supervised_tokens": [item[1] for item in counts], "padded_tokens": [padded_length(item[0]) for item in counts],
        "incorrect_finals": [int(not case["correct"]) for case in pool],
        "calculator_rows": [int(any(step.get("action") == "CALC" for step in case["steps"])) for case in pool],
        "trace_penalty": [trace_signals(case) for case in pool],
    }
    totals = {name: sum(values[i] for i in prior) for name, values in features.items()}
    assert totals == predecessor["budgets"]
    scenarios = {name: set(value["blocked_ids"]) for name, value in predecessor["comparisons"].items()}
    assert all(blocked <= set(reference_ids) for blocked in scenarios.values())

    args.output.mkdir(parents=True)
    artifact = args.output / "refill-release"
    with ReleaseWriter(artifact, 16, {"purpose": "ADE candidate supply replay", "split": "train",
                        "dataset_train_sha256": collection["splits_sha256"]["train"],
                        "capture_manifest_sha256": sha(frozen), "rollouts_sha256": sha(incoming)}) as writer:
        for index, (position, item) in enumerate(admitted, old_count):
            writer.write(json.dumps({"id": item["id"], "source_row": item["source_row"],
                                     "capture_position": position, "tokenized_sha256": counts[index][2],
                                     "training_record_sha256": sha(wire[index].encode()),
                                     "verified_calculator_steps": len(new_audit[item["id"]])}, sort_keys=True)+"\n")
    release_id = writer.manifest_sha256
    assert verify_release(artifact, snapshot_sha256=release_id)["rows"] == len(admitted)
    with ReleaseReader(artifact, snapshot_sha256=release_id) as reader:
        assert [json.loads(line)["id"] for line in reader] == ids[old_count:]

    results, full_solution = {}, {}
    prefixes = sorted({0, 24, 48, len(additions)})
    for prefix in prefixes:
        count = old_count + sum(position <= prefix for position, _ in admitted)
        window = {key: val[:count] for key, val in features.items()}
        one = {}
        for name, blocked in scenarios.items():
            status, selection = optimize(window, totals, prior, blocked, ids[:count])
            row = {"status": status}
            if prefix == 0:
                assert status == predecessor["comparisons"][name]["status"]
            if selection is not None:
                row.update({"selected": [ids[i] for i in selection],
                            "replacements": len(set(prior) - set(selection)),
                            "refill_rows_used": sum(i >= old_count for i in selection)})
                if prefix == len(additions):
                    full_solution[name] = selection
            one[name] = row
        results[str(prefix)] = {"available_candidates": count, "cases": one}
        print(prefix, count, Counter(row["status"] for row in one.values()), flush=True)

    pool_path = args.output / "pool.jsonl"
    full_bytes = "".join(wire).encode()
    pool_path.write_bytes(full_bytes)
    cfg = {"data": {"fixed_training_data": str(pool_path), "fixed_training_data_sha256": sha(full_bytes),
                    "pool_size": len(pool), "dataset_name": "matched"}, "base_model": str(args.model),
           "select_size": len(prior), "judge_enrichment": {"enabled": False},
           "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}}}
    deliveries = {}
    for name, selection in full_solution.items():
        hashes = engine_bind(args, cfg, name, selection, rows)
        request = {"dataset_name": "matched", "dataset_dir": str(args.output / name)}
        native = materialized_training_inputs(SimpleNamespace(sft={"request": request}), args.model, SYSTEM, args.output / "native" / name)
        assert (native["rows"], native["input_tokens"], native["supervised_tokens"]) == (
            totals["rows"], totals["input_tokens"], totals["supervised_tokens"],
        )
        deliveries[name] = {"engine_training_data_sha256": hashes["selected-examples.json"], "native": native}
    receipt = {"old_rollouts_sha256": sha(original_bytes), "refill_rollouts_sha256": sha(incoming),
               "old_pool_sha256": predecessor["pool_sha256"], "expanded_pool_sha256": sha(full_bytes),
               "refill_release_sha256": release_id, "refill_gate": dict(gate), "budgets": totals,
               "prefixes": results, "full_prefix_engine_deliveries": deliveries}
    (args.output / "refill-results.json").write_bytes(as_json(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stem", "ade", "curation", "capture", "model", "output"):
        parser.add_argument("--" + key, required=True, type=lambda value: Path(value).resolve())
    run(parser.parse_args())
