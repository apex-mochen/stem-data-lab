"""Materialize an Analyzer attempt with a real Engine-published candidate audit."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import sys

# The Windows replay exercises Analyzer packaging but never uses Run locks.
# Fail explicitly if a future change starts using a POSIX lock in this path.
if sys.platform == "win32":
    import types

    def unexpected_lock(*_args):
        raise RuntimeError("Windows replay unexpectedly requested a POSIX lock")

    fcntl = types.ModuleType("fcntl")
    fcntl.flock = unexpected_lock
    fcntl.LOCK_EX, fcntl.LOCK_UN = 2, 8
    sys.modules["fcntl"] = fcntl


    # Load the real workspace and experiment modules without the package facade,
    # whose eager imports also initialize the unrelated Linux-only reward grader.
    import ade
    runtime_package = types.ModuleType("ade.agent_runtime")
    runtime_package.__path__ = [str(Path(ade.__file__).parent / "agent_runtime")]
    sys.modules["ade.agent_runtime"] = runtime_package
from ade.agent_runtime.experiment_package import EngineExperimentPackageBuilder
from ade.agent_runtime.workspace import WorkspaceManager
from ade.core.agent import AgentCall, AgentCallScope, AgentRole, AttemptKind
from ade.engine.storage.object_store import FileEngineObjectStore
from ade.engine.trial_artifacts import TrialArtifactPublisher, write_sft_selection_audit
from ade.tasks.contracts import AgentContextReference
from ade.tasks.data_selection.plugin import plugin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    engine_root = out / "published"
    publisher = TrialArtifactPublisher(engine_root)
    scope = ("lookup-replay", "sft", "p000", "t001")
    workspace = publisher.workspace(*scope)
    start = perf_counter()
    records = write_sft_selection_audit(
        workspace, selection_path=args.selection / "selection-result.json",
        selected_data_path=args.selection / "selected-examples.json", candidate_pool_path=args.pool,
    )
    manifest_path = publisher.publish(workspace, trial_status="partial", records=records)
    publish_seconds = perf_counter() - start
    io = FileEngineObjectStore(out / "objects")
    io.put_json("engine://raw", {"units": [], "schema_version": "2"})
    io.put_json("engine://result", {"trial_artifact_manifest_path": str(manifest_path)})
    package = EngineExperimentPackageBuilder(io).build(
        "engine://raw", result_ref="engine://result", task_id=plugin.task_id,
        evidence_specs=plugin.analyzer_evidence_specs,
    )
    manifest = json.loads(package["experiment/manifest.json"])
    references = tuple(
        AgentContextReference(item["path"], item["storage"]["uri"],
                              item["storage"]["sha256"], item["storage"]["size_bytes"])
        for item in manifest["artifacts"] if item.get("storage", {}).get("mode") == "durable_reference"
    )
    assert len(references) == 1 and references[0].path.endswith("/candidate_pool.jsonl")
    run_id, coordinator_id, plan_id, trial_id = scope
    call = AgentCall(
        call_id="replay-audit", run_id=run_id, role=AgentRole.ANALYZER,
        skill_id="ade-analyze-data-selection-trial", subject_id=trial_id, basis_revision=1,
        max_retries=0, target_subject_ref="/".join(scope), scope=AgentCallScope.TRIAL,
        coordinator_id=coordinator_id, plan_id=plan_id, trial_id=trial_id,
    )
    manager = WorkspaceManager(out / "agent", trial_artifacts_root=engine_root)
    attempt = manager.create_attempt(
        call, 1, AttemptKind.INITIAL, dict(package) | {
            "manifest.json": b"{}", "action.json": b"{}", "task.json": b"{}",
        }, references,
    )
    experiment = attempt / "input" / "experiment"
    source = workspace.audit / "data_selection" / "candidate_pool.jsonl"
    assert (attempt / "input" / references[0].path).samefile(source)
    manifest = json.loads((experiment / "manifest.json").read_bytes())
    pool = next(a for a in manifest["artifacts"] if a.get("kind") == "candidate_pool")
    index = next((a for a in manifest["artifacts"] if a.get("kind") == "candidate_pool_index"), None)
    catalog = json.loads(package["experiment/evidence-catalog.json"])
    selected_pool = next(p for p in catalog["pools"] if p["pool_id"] == "selected_examples")
    selected = [row["candidate_record_id"] for row in selected_pool["candidate_relations"]]
    assert len(selected) == 384
    query = [selected[-1], *selected[::48], selected[-1]]
    metrics = {
        "publish_seconds": publish_seconds,
        "pool_sha256": pool["sha256"], "pool_bytes": pool["size_bytes"], "pool_rows": pool["record_count"],
        "index_bytes": index["size_bytes"] if index else 0,
        "experiment": str(experiment), "query": query,
    }
    (out / "build.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"published in {publish_seconds:.3f}s; {metrics['index_bytes']} index bytes")


if __name__ == "__main__":
    main()
