"""Regenerate frozen terminal-only trajectories and queue the new evidence."""

import argparse
from fractions import Fraction
import json
from pathlib import Path
import sys

from collect import MODEL_ID, MODEL_SHA256, local_server
from calculator_ablation import read_split
from piccolo_audit import dump, normalized, sha
from rollout_trajectory import ACTION, MAX_TURNS, SYSTEM, complete, run_case
from trajectory_audit import NUMBER, audit_record, evaluate_expression


REPAIR_PROMPT = (
    SYSTEM + " Your first reply must be CALC with arithmetic relevant to the question."
    " Only reply FINAL after you have attempted that calculation."
)
ARMS = ("baseline", "calculator", "withheld_first")


def source_cohort(experiment):
    raw = normalized(experiment / "train-rollouts.jsonl")
    collection = json.loads(normalized(experiment / "collection.json"))
    receipt = normalized(experiment.parent / "ade-matched-llamafactory/piccolo-selection-audit.json")
    audit = json.loads(receipt)
    if sha(raw) != collection["rollouts_sha256"] or sha(raw) != audit["source_rollout_sha256"]:
        raise ValueError("Frozen source does not match the collection and selection receipts")
    ids = {
        row["id"] for row in audit["single_flag_sensitivity"]
        if row["selected_pack_strictly_worse_if_flagged"] and not row["calculator_turns"]
    }
    cases = [case for line in raw.splitlines() if (case := json.loads(line))["id"] in ids]
    if not cases or len(cases) != len(ids) or any(
        len(case["steps"]) != 1 or case["steps"][0]["verdict"] != "final" for case in cases
    ):
        raise ValueError("Expected the frozen terminal-only source cases")
    return cases, {
        "format": "calculator-first-terminal-repair-v1",
        "source_rollouts_sha256": sha(raw), "selection_audit_sha256": sha(receipt),
        "source_ids": [case["id"] for case in cases], "train_sha256": collection["splits_sha256"]["train"],
        "engine_version": collection["engine_version"],
        "model": MODEL_ID, "model_sha256": MODEL_SHA256, "seed": collection["seed"], "max_turns": MAX_TURNS,
        "baseline_prompt": SYSTEM, "repair_prompt": REPAIR_PROMPT, "arms": list(ARMS),
    }


def stable_case(case):
    return {**case, "steps": [
        {key: value for key, value in step.items() if key != "usage"} for step in case["steps"]
    ]}


def generate(args):
    cases, protocol = source_cohort(args.experiment)
    train = read_split(args.data, "train")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_bytes(dump(protocol))
    seed = protocol["seed"]
    with local_server(args) as (endpoint, engine):
        if engine.splitlines() != protocol["engine_version"].splitlines():
            raise ValueError("Use the model runtime recorded by the original collection")
        for index, source in enumerate(cases):
            ordinal = source["source_row"]
            row = train[ordinal]
            if source["id"] != f"gsm8k-train:{ordinal}" or source["question"] != row["question"]:
                raise ValueError("Case is absent from the official training source")
            baseline = run_case(row, ordinal, endpoint, MODEL_ID, seed)
            baseline["id"] = source["id"]
            messages = [{"role": "system", "content": REPAIR_PROMPT}, {"role": "user", "content": row["question"]}]
            raw, finish, usage = complete(endpoint, MODEL_ID, messages, seed + ordinal * MAX_TURNS)
            prefix = ({"raw": raw, "finish_reason": finish},)
            order = ARMS[1:] if index % 2 == 0 else ARMS[1:][::-1]
            record = {"id": source["id"], "source_case_sha256": sha(dump(source)),
                      "baseline": baseline, "first_prompt_usage": usage}
            for arm in order:
                record[arm] = run_case(
                    row, ordinal, endpoint, MODEL_ID, seed, system_prompt=REPAIR_PROMPT,
                    prefix=prefix, withhold_first_result=arm == "withheld_first",
                )
                record[arm]["id"] = source["id"]
            (args.output / f"{ordinal}.json").write_bytes(dump(record))
            print(source["id"], *(record[arm]["final"] for arm in ARMS), flush=True)


def verify_pair(source, pair):
    if pair["id"] != source["id"] or pair["source_case_sha256"] != sha(dump(source)):
        raise ValueError("Replay changed the frozen source")
    for arm in ARMS:
        branch = pair[arm]
        if any(branch[key] != source[key] for key in ("id", "question", "source_row", "target")):
            raise ValueError("Regeneration changed case identity")
        terminal = [step for step in branch["steps"] if step["verdict"] == "final"]
        answer = None
        if terminal:
            last = branch["steps"][-1]
            match = ACTION.search(last["raw"])
            if (
                terminal != [last] or last["finish_reason"] == "length" or match is None
                or match[1].upper() != "FINAL" or not NUMBER.fullmatch(match[2].strip())
            ):
                raise ValueError("Unexpected recorded final response")
            answer = str(Fraction(match[2].strip().replace(",", "")))
        if branch["final"] != answer or branch["correct"] != (answer == source["target"]):
            raise ValueError("Final response or correctness does not match the verified target")
        for step in branch["steps"]:
            if "observed" not in step:
                continue
            actual, _ = evaluate_expression(step["argument"])
            expected_feedback = (
                "Calculator result withheld. Continue."
                if step["turn"] == 0 and arm == "withheld_first"
                else f"Calculator result: {actual}. Continue."
            )
            if str(actual) != step["observed"] or expected_feedback != step["feedback"]:
                raise ValueError("Recorded calculator outcome or intervention failed replay")
    first, masked = (pair[arm]["steps"][0] for arm in ARMS[1:])
    if {k: v for k, v in first.items() if k != "feedback"} != {
        k: v for k, v in masked.items() if k != "feedback"
    }:
        raise ValueError("Both branches must start from the same action")
    return first


def write_release(directory, rows, provenance):
    from curation_lab.release import ReleaseReader, ReleaseWriter, verify_release

    with ReleaseWriter(directory, 8, provenance) as writer:
        for row in rows:
            writer.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    snapshot = writer.manifest_sha256
    verify_release(directory, snapshot_sha256=snapshot)
    with ReleaseReader(directory, snapshot_sha256=snapshot) as reader:
        if list(map(json.loads, reader)) != rows:
            raise ValueError("Release rows differ from their source")
    return snapshot


def publish(args):
    from curation_lab.feedback_packet import export_packet
    from curation_lab.feedback_review import EVIDENCE_FORMAT, RUBRIC
    from curation_lab.trajectory_review import PURPOSE

    cases, protocol = source_cohort(args.experiment)
    protocol_bytes = (args.input / "protocol.json").read_bytes()
    if protocol_bytes != dump(protocol):
        raise ValueError("Recorded protocol differs from the source cohort")
    records, assignments = [], []
    for source in cases:
        pair = json.loads((args.input / f'{source["source_row"]}.json').read_bytes())
        first = verify_pair(source, pair)
        record = {arm: stable_case(pair[arm]) for arm in ARMS}
        record.update(
            id=source["id"], source_case_sha256=pair["source_case_sha256"], review_id=None,
            source_final=source["final"], source_correct=source["correct"],
            baseline_matches_source=record["baseline"] == stable_case(source),
        )
        if "observed" in first:
            material = {"question": source["question"], "previous_actions": [],
                        "action": first["argument"], "result": first["observed"]}
            review_id = "r-" + sha(dump(["terminal-repair-v1", material]))[:20]
            assignments.append({"ordinal": len(assignments), "review_id": review_id, "record": material})
            record["review_id"] = review_id
        records.append(record)
    if len({item["review_id"] for item in assignments}) != len(assignments):
        raise ValueError("Identical evidence needs a shared assignment")
    args.output.mkdir(parents=True, exist_ok=False)
    lineage = {key: protocol[key] for key in ("source_rollouts_sha256", "selection_audit_sha256")}
    lineage["protocol_sha256"] = sha(protocol_bytes)
    candidates = write_release(args.output / "candidates", records, {**lineage, "purpose": "provisional-repair"})
    review, packet_digest = None, None
    if assignments:
        review = write_release(args.output / "review", assignments, {
            **lineage, "purpose": PURPOSE, "format": EVIDENCE_FORMAT,
            "reviewer": "independent-review-pending", "rubric_notes_sha256": sha(RUBRIC.encode()),
        })
        packet = dump(export_packet(args.output / "review", snapshot_sha256=review))
        (args.output / "blind-review.json").write_bytes(packet)
        packet_digest = sha(packet)
    report = {
        **lineage, "rows": len(records), "candidates_sha256": candidates, "review_sha256": review,
        "blind_packet_sha256": packet_digest,
        "correct": {arm: sum(row[arm]["correct"] for row in records) for arm in ARMS},
        "source_correct": sum(row["source_correct"] for row in records),
        "baseline_matches_source": sum(row["baseline_matches_source"] for row in records),
        "reviewable": len(assignments),
        "correct_and_reviewable": sum(bool(row["review_id"]) and row["calculator"]["correct"] for row in records),
        "independent_verdicts": 0,
    }
    (args.output / "receipt.json").write_bytes(dump(report))
    print(json.dumps(report))


def stage_teacher_repairs(args):
    cases, protocol = source_cohort(args.experiment)
    train = read_split(args.data, "train")
    rows = []
    for source in cases:
        ordinal = source["source_row"]
        official = train[ordinal]
        annotated = audit_record(official, split="train", ordinal=ordinal, source_sha256=protocol["train_sha256"])
        raw_final = annotated["final_annotation"]
        if official["question"] != source["question"] or raw_final is None:
            raise ValueError("Reference does not match the pinned training trajectory")
        final = str(Fraction(raw_final.replace(",", "")))
        actions = annotated["steps"]
        if (
            not actions or any(step["verdict"] != "new_verified_action" for step in actions)
            or actions[-1]["exact_result"] != final or final != source["target"]
        ):
            raise ValueError("Reference arithmetic does not support the expected training target")
        steps = [
            {"turn": index, "action": "CALC", "argument": step["annotation"].rpartition("=")[0].strip(),
             "observed": step["exact_result"], "reference_span": step["span"]}
            for index, step in enumerate(actions)
        ]
        rows.append({
            "id": source["id"], "question": source["question"],
            "source": annotated["source"], "source_case_sha256": sha(dump(source)),
            "official_training_row_sha256": sha(dump(official)), "previous_final": source["final"],
            "steps": steps, "final": final,
            "status": "teacher-derived-candidate",
        })
    args.output.mkdir(parents=True, exist_ok=False)
    lineage = {key: protocol[key] for key in ("source_rollouts_sha256", "selection_audit_sha256", "train_sha256")}
    snapshot = write_release(args.output / "repairs", rows, {**lineage, "purpose": "teacher-reference-repair"})
    receipt = {
        **lineage, "snapshot_sha256": snapshot, "rows": len(rows),
        "verified_actions": sum(len(row["steps"]) for row in rows),
    }
    (args.output / "receipt.json").write_bytes(dump(receipt))
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=Path(__file__).resolve().parent)
    commands = parser.add_subparsers(dest="command", required=True)
    capturing = commands.add_parser("generate")
    for name in ("model", "engine", "data", "output"):
        capturing.add_argument("--" + name, type=Path, required=True)
    capturing.add_argument("--port", default=18376, type=int)
    capturing.add_argument("--threads", default=8, type=int)
    releasing = commands.add_parser("publish")
    for name in ("curation", "input", "output"):
        releasing.add_argument("--" + name, type=Path, required=True)
    teacher = commands.add_parser("stage-teacher")
    for name in ("curation", "data", "output"):
        teacher.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args)
    else:
        sys.path.insert(0, str(args.curation.resolve()))
        if args.command == "publish":
            publish(args)
        else:
            stage_teacher_repairs(args)
