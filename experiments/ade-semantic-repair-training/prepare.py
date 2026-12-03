"""Publish a matched repair corpus and pass it through ADE's actual binding."""

import argparse
import asyncio
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

ARMS = ("original", "repair", "perturbed")
SYSTEM = "Solve the math problem. Reply with only the final number in the form #### <number>."


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def read_rows(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return [json.loads(line) for line in raw.splitlines() if line.strip()], sha(raw)


def answer(row):
    return str(Fraction(row["answer"].rsplit("####", 1)[-1].strip().replace(",", "")))


def publish(root, rows, metadata):
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release

    with ReleaseWriter(root, 16, metadata, activate=False) as writer:
        for row in rows:
            writer.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    revision = writer.manifest_sha256
    assert verify_release(root, snapshot_sha256=revision)["rows"] == len(rows)
    with ReleaseReader(root, snapshot_sha256=revision) as reader:
        recovered = [json.loads(raw) for raw in reader]
    assert recovered == rows
    return revision, recovered


def bind(output, arm, recovered, tokenizer, selected):
    from ade.tasks.contracts import ArtifactCompilationRequest, ArtifactDelivery, EngineArtifactBindingRequest
    from ade.tasks.data_selection.compiler import compile_artifact
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.realizer import SelectionRealizer

    input_bytes = b"".join((json.dumps(item["data"], ensure_ascii=False, sort_keys=True) + "\n").encode()
                           for item in recovered)
    source = output / f"{arm}-pool.jsonl"
    source.write_bytes(input_bytes)
    ids = [f"openthoughts-{i:04d}" for i, item in enumerate(recovered) if item["id"] in selected]
    script = ("async def select_trajectories(candidate_inventory, select_size, judge):\n"
              f"    return {ids!r}\n").encode()
    config = {
        "data": {"fixed_training_data": str(source.resolve()), "fixed_training_data_sha256": sha(input_bytes),
                 "pool_size": len(recovered), "dataset_name": "stem_math"},
        "select_size": len(selected), "base_model": str(tokenizer.resolve()),
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": SYSTEM}},
        "judge_enrichment": {"enabled": False},
    }
    compiled = compile_artifact(ArtifactCompilationRequest(
        ArtifactDelivery("repair-replay.v1", "selection.py", "data_selection_proposal", script, {}), config, {},
    ))
    req = dict(binding_uri=f"run://semantic-repair/{arm}", compiled_kind=compiled.kind,
               compiled_content=compiled.content, task_config=config, engine_config={"sft": {}})
    initial = bind_engine_artifact(EngineArtifactBindingRequest(**req))
    dataset = initial.input_payload["sft"]["dataset"]
    objects = {item.uri: item.content for item in initial.objects}
    realization = asyncio.run(SelectionRealizer().realize(
        compiled.content, objects[dataset["candidate_inventory_ref"]], objects[dataset["training_data_ref"]],
        select_size=len(selected),
    ))
    candidate_pool = {"stats": dataset["pool_stats"]}
    final = bind_engine_artifact(EngineArtifactBindingRequest(**req, final_realization={
        "schema_version": "ade.data_selection_realization.v1", "selection": realization.selection,
        "selected_rows": list(realization.selected_rows), "candidate_pool": candidate_pool,
    }))
    assert realization.selection["selected_ids"] == ids
    expected = [item for item in recovered if item["id"] in selected]
    for item in final.objects:
        if item.uri.endswith("selected-examples.json"):
            assert json.loads(item.content) == [row["data"] for row in expected]
            payload = item.content
            break
    else:
        raise ValueError("ADE did not emit selected examples")
    (output / f"{arm}-selected.json").write_bytes(payload)
    return {"pool_sha256": sha(input_bytes), "selected_sha256": sha(payload), "ade_ids": ids,
            "source_ids": [item["id"] for item in expected], "stats": dataset["pool_stats"]}


def prepare(args):
    sys.path[:0] = [str(args.ade.resolve()), str(args.curation.resolve())]
    experiment = Path(__file__).resolve().parents[1] / "ade-trajectory-selection"
    pool, rollout_sha = read_rows(experiment / "train-rollouts.jsonl")
    collection = json.loads((experiment / "collection.json").read_bytes())
    replay = experiment / "semantic-repair"
    pairs, pair_sha = read_rows(replay / "semantic-pairs.jsonl")
    replay_receipt = json.loads((replay / "semantic-repair.json").read_bytes())
    earlier = json.loads((experiment / "semantic-release.json").read_bytes())
    assert rollout_sha == collection["rollouts_sha256"] == earlier["source_rollouts_sha256"]
    assert pair_sha == replay_receipt["pairs_sha256"] == earlier["initial_replay_sha256"]
    train, train_sha = read_rows(args.data / "train.jsonl")
    test, test_sha = read_rows(args.data / "test.jsonl")
    assert train_sha == replay_receipt["source_train_sha256"]
    closed = {case["id"] for case in pool if case["final"] is not None}
    known = {case["id"]: case for case in pool}
    edited = {pair["id"]: pair for pair in pairs}
    assert len(known) == len(pool) == 96 and len(closed) == 74 and len(edited) == len(pairs) == 18
    anchors = sorted(closed - edited.keys(), key=lambda i: sha(f"repair-control-v1:{i}".encode()))[:6]
    selected = set(anchors) | edited.keys()
    assert selected <= known.keys() and len(selected) == 24

    sorted_test = sorted(enumerate(test), key=lambda item: sha(item[1]["question"].encode()))
    held = [{"source_row": i, "question": row["question"], "answer": answer(row)}
            for i, row in sorted_test[384:512]]
    normalized = lambda question: " ".join(question.casefold().split())
    train_questions = {normalized(row["question"]) for row in train}
    assert not train_questions.intersection(normalized(row["question"]) for row in held)
    assert len({normalized(row["question"]) for row in held}) == 128

    args.output.mkdir(parents=True, exist_ok=False)
    versions = {}
    for arm in ARMS:
        rows = []
        for case in pool:
            identity, ordinal = case["id"], case["source_row"]
            target = answer(train[ordinal])
            assert case["question"] == train[ordinal]["question"] and Fraction(case["target"]) == Fraction(target)
            source_hash = sha(wire(case))
            question = case["question"]
            if identity in edited:
                pair = edited[identity]
                assert pair["source_case_sha256"] == source_hash
                steps = {key: trace["steps"][0] for key, trace in pair["arms"].items()}
                assert all(step["replayed"] and step["action"] == "CALC" for step in steps.values())
                assert steps["original"]["raw"] == case["steps"][0]["raw"]
                assert steps["repair"]["raw"] == steps["perturbed"]["raw"]
                assert steps["repair"]["feedback"] != steps["perturbed"]["feedback"]
                step = steps[arm]
                assert Fraction(step["feedback"].removeprefix("Calculator result: ").removesuffix(". Continue.")) != Fraction(target)
                question = f"{question}\n\nCalculator notes:\n{step['raw']}\n{step['feedback']}"
            rows.append({"id": identity, "source_row": ordinal, "source_case_sha256": source_hash,
                         "data": {"conversations": [
                            {"from": "user", "value": question},
                            {"from": "assistant", "value": f"<think>\n</think>\n#### {target}"},
                         ]}})
        provenance = {"arm": arm, "rollout_sha256": rollout_sha, "replay_sha256": pair_sha,
                      "semantic_baseline": earlier["baseline_sha256"], "semantic_repair": earlier["repaired_sha256"]}
        revision, recovered = publish(args.output / "release", rows, provenance)
        versions[arm] = {"snapshot_sha256": revision, **bind(args.output, arm, recovered, args.model, selected)}
    assert all(version["source_ids"] == versions["original"]["source_ids"] for version in versions.values())
    assert len({version["selected_sha256"] for version in versions.values()}) == 3
    held_bytes = wire(held)
    (args.output / "holdout.json").write_bytes(held_bytes)
    receipt = {"rollout_sha256": rollout_sha, "rollout_replay_sha256": pair_sha, "train_sha256": train_sha,
               "test_sha256": test_sha, "holdout_sha256": sha(held_bytes), "holdout_source_rows": [row["source_row"] for row in held],
               "heldout_hash_rank_range": [384, 512], "system": SYSTEM, "rows": len(pool), "interventions": len(pairs),
               "anchors": anchors, "variants": versions}
    (args.output / "receipt.json").write_bytes(wire(receipt))
    print(json.dumps({"pool": len(pool), "selected": len(selected), "holdout": len(held),
                      "snapshots": {key: value["snapshot_sha256"] for key, value in versions.items()}}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ade", "curation", "data", "model", "output"):
        parser.add_argument(arg, type=Path)
    prepare(parser.parse_args())
