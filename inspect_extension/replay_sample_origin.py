"""Run two native retries over frozen calculator traces and publish verified lineage."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from curation_lab.release import ReleaseReader, ReleaseWriter
from inspect_ai import Task, eval, task
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, write_eval_log
from inspect_ai.solver import TaskState, solver
from replay_tool_executions import replay_actions
from stem_trajectory import tool_execution_trajectory
from stem_trajectory.retry_origin import (
    canonical,
    capture,
    file_digest,
    index_entries,
    retry_and_capture,
    verify,
    write_new,
)


@solver
def controlled_replay(control: str):
    execute = replay_actions(False, approval_replay=True)
    settings = json.loads(Path(control).read_bytes())
    failures = {tuple(key) for key in settings["fail"]}

    async def run(state: TaskState, generate) -> TaskState:
        state.metadata["recorded_execution_attempt"] = settings["attempt"]
        state = await execute(state, generate)
        if (state.sample_id, state.epoch) in failures:
            raise RuntimeError(
                "Injected attempt-level failure after replaying the frozen actions"
            )
        return state

    return run


@task
def retry_rollouts(data: str, control: str) -> Task:
    cases = [json.loads(line) for line in Path(data).read_bytes().splitlines()]
    return Task(
        dataset=[
            Sample(
                id=case["id"],
                input=case["question"],
                target=case["target"],
                metadata={
                    "source_row": case["source_row"],
                    "steps": case["steps"],
                    "recorded_final_match": case["correct"],
                },
            )
            for case in cases
        ],
        solver=controlled_replay(control),
        epochs=2,
        scorer=tool_execution_trajectory("calculator"),
    )


def expected_failure(action, phrase: str) -> None:
    try:
        action()
    except ValueError as error:
        if phrase in str(error):
            return
        raise
    raise RuntimeError(f"Missing expected validation error: {phrase}")


def publish(
    root: Path, log: EvalLog, manifest: dict[str, Any], manifest_pin: str
) -> str:
    entries = index_entries(manifest["samples"])
    records = []
    for sample in log.samples or []:
        origin = entries[sample.id, sample.epoch]
        score = sample.scores["tool_execution_trajectory"]
        saved_score = json.loads(
            canonical(score.model_dump(mode="json"), allow_non_finite=True),
            parse_constant=lambda name: {"non_finite": name},
        )
        records.append(
            {
                "id": f"{sample.id}@epoch-{sample.epoch}",
                "source_row": sample.metadata["source_row"],
                "epoch": sample.epoch,
                "question": sample.input,
                "steps": sample.metadata["steps"],
                "score": saved_score,
                "origin": origin,
            }
        )
    provenance = {
        "purpose": "inspect-sample-origin-evidence",
        "retry_manifest_sha256": manifest_pin,
    }
    with ReleaseWriter(root, 12, provenance, activate=False) as writer:
        for row in records:
            writer.write(canonical(row).decode("utf-8"))
    snapshot = writer.manifest_sha256
    with ReleaseReader(root, snapshot_sha256=snapshot) as reader:
        if (
            reader.provenance != provenance
            or [json.loads(line) for line in reader] != records
        ):
            raise RuntimeError("Curation Lab read back a different release")
    return snapshot


def replay(data: Path, out: Path) -> None:
    data = data.resolve()
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    controls = out / "failures.json"
    logs = out / "logs"
    cases = [json.loads(line) for line in data.read_bytes().splitlines()]
    ids = [case["id"] for case in cases]
    fail = [
        (identity, epoch)
        for index, identity in enumerate(ids[:10])
        for epoch in [index % 2 + 1]
    ]
    failures = [fail, fail[::3], []]
    # Fail 10, then 4, then 0. The last log should trace 30, 6, and 4 successful samples to the three attempts.
    paths, manifests, pins = [], [], []
    eval_ids, counts = [], []
    invocation = f"{Path(__file__).resolve()}@retry_rollouts"
    options = {
        "log_dir": str(logs),
        "display": "none",
        "log_format": "eval",
        "fail_on_error": False,
    }
    for index, planned in enumerate(failures):
        controls.write_bytes(canonical({"attempt": index + 1, "fail": planned}))
        manifest = out / f"attempt-{index + 1}.json"
        if not paths:
            (live,) = eval(
                invocation,
                model="mockllm/model",
                task_args={"data": str(data), "control": str(controls)},
                **options,
            )
            log_path = Path(live.location)
            pin = write_new(manifest, capture(log_path))
        else:
            log_path, pin = retry_and_capture(
                paths[-1], manifests[-1], pins[-1], manifest, **options
            )
        read, _ = verify(log_path, manifest, pin)
        observed = {
            (sample.id, sample.epoch)
            for sample in read.samples or []
            if sample.error is not None
        }
        if (
            observed != set(planned)
            or len(read.samples or []) != 40
            or read.stats.model_usage
        ):
            raise RuntimeError(
                f"Native attempt {index + 1} differed from its planned replay"
            )
        paths.append(log_path)
        manifests.append(manifest)
        pins.append(pin)
        eval_ids.append(read.eval.eval_id)
        counts.append({"failed": len(observed), "samples": len(read.samples or [])})
        print(
            f"Attempt {index + 1}: {len(observed)} failures, {len(read.samples or [])} persisted samples",
            flush=True,
        )
    final_log, result = verify(paths[-1], manifests[-1], pins[-1])
    final_entries = index_entries(result["samples"])
    origin_counts = Counter()
    total_tools = 0
    for sample in final_log.samples or []:
        completed_in = sample.metadata["recorded_execution_attempt"]
        evidence = final_entries[sample.id, sample.epoch]
        if evidence["origin_eval_id"] != eval_ids[completed_in - 1] or sample.error:
            raise RuntimeError(
                "Manifest origin differs from the executing solver attempt"
            )
        origin_counts[completed_in] += 1
        total_tools += sum(event.event == "tool" for event in sample.events)
    if origin_counts != {1: 30, 2: 6, 3: 4}:
        raise RuntimeError("Retry actually reused a different set of samples")

    exported = out / "relocated"
    exported.mkdir()
    moved = exported / "handoff.eval"
    moved_manifest = exported / "lineage.json"
    shutil.copyfile(paths[-1], moved)
    shutil.copyfile(manifests[-1], moved_manifest)
    read, proof = verify(moved, moved_manifest, pins[-1])
    original_release = publish(out / "original-release", final_log, result, pins[-1])
    moved_release = publish(out / "relocated-release", read, proof, pins[-1])
    if original_release != moved_release:
        raise RuntimeError("Relocation changed the content-addressed review release")

    expected_failure(
        lambda: verify(paths[0], moved_manifest, pins[-1]), "Inspect log SHA-256"
    )
    expected_failure(
        lambda: verify(moved, moved_manifest, "0" * 64), "Retry manifest SHA-256"
    )
    expected_failure(
        lambda: capture(moved, parent=moved_manifest, parent_sha256=pins[-1]),
        "Repeated eval ID",
    )
    changed = out / "changed.eval"
    read.samples[0].metadata["source_row"] = -1
    write_eval_log(read, str(changed))
    expected_failure(
        lambda: capture(changed, parent=manifests[1], parent_sha256=pins[1]),
        "Completed parent sample changed",
    )
    report = {
        "attempt_counts": counts,
        "origin_counts": dict(origin_counts),
        "final_tool_events": total_tools,
        "data_sha256": file_digest(data),
        "final_archive_sha256": file_digest(moved),
        "final_manifest_sha256": pins[-1],
        "review_release_sha256": moved_release,
        "verified_after_relocation": True,
        "new_model_calls": 0,
        "negative_cases": [
            "older log",
            "incorrect manifest pin",
            "repeated attempt",
            "altered completed sample",
        ],
    }
    write_new(out / "summary.json", report)
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.data, args.output)
