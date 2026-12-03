"""Replay a pinned real corpus through ADE's scripted workflow and SFT handoff."""

import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def expect_pin_mismatch(operation):
    try:
        operation()
    except ValueError as error:
        if "fixed_training_data_sha256 mismatch:" not in str(error):
            raise
        return str(error)
    raise AssertionError("Replaced input passed the old source pin")


def run(args):
    if sys.platform != "linux":
        raise RuntimeError("This replay requires Linux and real fcntl file locks")
    import resource

    sys.path.insert(0, str(args.ade.resolve()))
    from ade.agent_runtime.context import RoleContextPackager
    from ade.core.agent import AgentRole
    from ade.core.run import RunStatus
    from ade.core.trial import TrialOutcome
    from ade.memory.repository import FileRunRepository
    from ade.tasks.contracts import EngineArtifactBindingRequest
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.fixed_pool import build_fixed_pool_from_task
    from ade.tasks.registry import default_task_registry
    from examples import scripted_run as scripted

    receipt = json.loads(args.receipt.read_bytes())
    expected = receipt["variants"]["original"]
    selected_ids = expected["ade_ids"]
    source_bytes = args.pool.read_bytes()
    require(sha256(source_bytes) == expected["pool_sha256"], "Fixture digest mismatch")
    require(len(source_bytes.splitlines()) == receipt["rows"], "Fixture row count mismatch")
    require(len(selected_ids) == 24, "Expected the frozen 24-row selection")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "pinned-pool.jsonl"
    source.write_bytes(source_bytes)
    workflow = output / "workflow"
    workflow.mkdir()
    seen_builder = []
    training_input = {}
    final_realization = None
    config_for_run = None
    task_constructor = scripted.ResolvedTask

    def configure_task(*parts, config):
        nonlocal config_for_run
        config = deepcopy(config)
        config["base_model"] = str(args.tokenizer.resolve())
        config["select_size"] = len(selected_ids)
        config["data"].update(
            fixed_training_data=str(source),
            fixed_training_data_sha256=expected["pool_sha256"],
            pool_size=receipt["rows"],
        )
        config["prompt_protocol"]["system_prompt"]["content"] = receipt["system"]
        config_for_run = config
        return task_constructor(*parts, config=config)

    class ReplayAgent(scripted.ScriptedAgent):
        def invoke(self, *, skill, attempt, feedback_paths):
            super().invoke(skill=skill, attempt=attempt, feedback_paths=feedback_paths)
            action = json.loads((attempt / "input/action.json").read_bytes())
            if action["role"] != "artifact_builder":
                return
            relative = "task/training-data.jsonl"
            builder_source = (attempt / "input" / relative).read_bytes()
            require(builder_source == source_bytes, "Builder received different source bytes")
            manifest = json.loads((attempt / "input/manifest.json").read_bytes())
            item, = [item for item in manifest["inputs"] if item["path"] == relative]
            require(item["sha256"] == expected["pool_sha256"], "Builder manifest has the wrong digest")
            seen_builder.append(item["sha256"])
            (attempt / "output/selection.py").write_text(
                "async def select_trajectories(candidate_inventory, select_size, judge):\n"
                f"    return {selected_ids!r}\n",
                encoding="utf-8",
            )

    start = perf_counter()
    with patch.object(scripted, "ResolvedTask", configure_task):
        scripted.create_fixture(workflow)
    require(config_for_run is not None, "Fixture did not persist its resolved task")
    driver, worker, repository, agent = scripted.assemble(workflow, ReplayAgent())
    executor = worker.handlers["train_sft"].__self__
    scripted_train = executor.backend.train

    def audit_train(command, config):
        nonlocal final_realization
        dataset = config.sft["dataset"]
        delivered_bytes = Path(config.sft["request"]["data_file"]).read_bytes()
        selection = executor.io.read_json(dataset["selection_ref"])
        require(sha256(delivered_bytes) == expected["selected_sha256"], "SFT data bytes changed")
        require(selection["selected_ids"] == selected_ids, "SFT selection order changed")
        final_realization = executor.io.read_json(dataset["realization_report_ref"])
        pool_stats = dataset["pool_stats"]
        require(pool_stats["source_rows"] == receipt["rows"], "SFT candidate count changed")
        require(pool_stats["fixed_training_data_sha256"] == expected["pool_sha256"], "SFT source pin changed")
        require(final_realization["candidate_pool"]["stats"] == pool_stats, "Realization provenance diverged")
        training_input.update(
            pool_stats=pool_stats,
            selected_sha256=sha256(delivered_bytes),
            selected_ids=selection["selected_ids"],
            selection_token_count=selection["total_tokens"],
        )
        return scripted_train(command, config)

    executor.backend.train = audit_train
    transitions = []
    for _ in range(100):
        before = repository.load(scripted.RUN_ID)
        driver.reconcile_once(scripted.RUN_ID)
        after = repository.load(scripted.RUN_ID)
        if after.revision != before.revision:
            transitions.append(after.last_transition.kind)
        if after.status is RunStatus.COMPLETED:
            break
        require(after.status is RunStatus.RUNNING, f"Unexpected run status {after.status.value}")
        worker.run_once()
    else:
        raise RuntimeError("The workflow exceeded 100 reconciliation steps")
    elapsed = perf_counter() - start
    workflow_peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    persisted = FileRunRepository(workflow / "runs")
    state = persisted.load(scripted.RUN_ID)
    trial, = [trial for trial in state.trials if trial.kind.value == "search"]
    require(trial.archive_status.value == "archived", "Search trial was not archived")
    require(trial.outcome is TrialOutcome.SUCCEEDED, "Search trial did not succeed")
    require(seen_builder and training_input, "Builder or SFT backend proof missing")
    record = persisted.layout.trial_record_dir(
        scripted.RUN_ID, trial.coordinator_id, trial.plan_id, trial.trial_id,
    )
    require(record.is_dir(), "Persisted Trial Record missing")
    audit, = (workflow / "trial-artifacts").glob("**/data_selection/selected_examples.jsonl.gz")
    ordered_audit_ids = [json.loads(row)["record_id"] for row in gzip.decompress(audit.read_bytes()).splitlines()]
    require(ordered_audit_ids == selected_ids, "Archived selection order changed")

    def build_builder():
        owner = dict(run_id=state.run_id, coordinator_id=trial.coordinator_id, plan_id=trial.plan_id)
        target = dict(owner, trial_id=trial.trial_id)
        return RoleContextPackager(repository=persisted, tasks=default_task_registry()).build(
            run_id=state.run_id, role=AgentRole.ARTIFACT_BUILDER, subject_id=trial.trial_id,
            basis_revision=state.revision, action_id="replay-source-identity",
            coordinator_id=trial.coordinator_id, plan_id=trial.plan_id,
            action_fields={
                "owner_scope": owner,
                "target_scope": target,
                "owner_subject_ref": "/".join(owner.values()),
                "target_subject_ref": "/".join(target.values()),
                "source_artifact_ref_ids": list(trial.source_artifact_ref_ids),
            },
        )

    replacement = b"".join(reversed(source_bytes.splitlines(keepends=True)))
    require(replacement != source_bytes, "Replacement must change bytes at the same path")
    try:
        source.write_bytes(replacement)
        pin_errors = {
            "builder": expect_pin_mismatch(build_builder),
            "engine": expect_pin_mismatch(lambda: build_fixed_pool_from_task(config_for_run)),
        }
        rebound = deepcopy(config_for_run)
        rebound["data"]["fixed_training_data_sha256"] = sha256(replacement)
        _, _, rebound_stats = build_fixed_pool_from_task(rebound)
        pin_errors["final_binding"] = expect_pin_mismatch(lambda: bind_engine_artifact(
            EngineArtifactBindingRequest(
                binding_uri="run://replay/old-realization", compiled_kind="data_selection",
                compiled_content=b"unused", task_config=rebound, engine_config={"sft": {}},
                final_realization=final_realization,
            )
        ))
        require(
            rebound_stats["fixed_training_data_sha256"] == sha256(replacement),
            "The Engine reused a stale cached source after re-pinning",
        )
    finally:
        source.write_bytes(source_bytes)
    restored = build_builder().workspace_inputs()["task/training-data.jsonl"]
    require(restored == source_bytes, "Restored Builder source changed")

    return {
        "ade_revision": args.revision,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mode": "real ADE workflow with scripted agents, training response and review",
        "workflow_seconds": elapsed,
        "workflow_peak_rss_mib": workflow_peak_rss_mib,
        "source_rows": receipt["rows"],
        "source_sha256": expected["pool_sha256"],
        "agent_calls": dict(agent.roles),
        "builder_source_digests": seen_builder,
        "backend_input": training_input,
        "archived_selected_ids": ordered_audit_ids,
        "transitions": transitions,
        "final_revision": state.revision,
        "same_path_replacement": {"sha256": sha256(replacement), "stale_pin_errors": pin_errors},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("ade", "receipt", "pool", "tokenizer", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    result = run(args)
    body = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    (args.output / "receipt.json").write_text(body, encoding="utf-8")
    print(body, end="")


if __name__ == "__main__":
    main()
