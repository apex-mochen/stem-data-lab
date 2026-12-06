"""Replay the published evaluation, review, and training-pack lineage."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen


STEM = ("apex-mochen/stem-data-lab", "3a7d6927b9c2e21fbf46b990dc129489be8d31be")
CURATION = ("apex-mochen/llm-data-curation-lab", "2e444ad1ad8931a1b7fbf66d7cb02986fbb04e36")
GSM8K_TEST = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
)
EXPERIMENT = Path("experiments/ade-matched-llamafactory/refill/sft")
ROLLOUTS = Path("experiments/ade-trajectory-selection/train-rollouts.jsonl")


def checkout(destination, repository, revision, existing):
    if existing is None:
        subprocess.run(["git", "init", "--quiet", str(destination)], check=True)
        command = ["git", "-C", str(destination)]
        subprocess.run([*command, "config", "core.autocrlf", "false"], check=True)
        subprocess.run(
            [*command, "fetch", "--quiet", "--no-tags", "--depth=1",
             f"https://github.com/{repository}.git", revision],
            check=True,
        )
        subprocess.run([*command, "checkout", "--quiet", "--detach", revision], check=True)
    else:
        destination = existing
        command = ["git", "-C", str(destination)]
    actual = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output([*command, "status", "--porcelain", "--untracked-files=no"], text=True)
    if actual != revision or changes:
        raise ValueError(f"Expected an unmodified checkout of {repository}@{revision}: {destination}")
    return destination


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def child(script, env, *args):
    return subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        env=env, capture_output=True, encoding="utf-8", timeout=90,
    )


def require_success(job):
    if job.returncode:
        raise RuntimeError(job.stderr.strip() or job.stdout.strip())


def read_test_split(path, expected_digest):
    if path is None:
        with urlopen(GSM8K_TEST, timeout=45) as response:
            payload = response.read(4 * 1024 * 1024)
    else:
        payload = path.read_bytes()
    if sha(payload) != expected_digest:
        raise ValueError("GSM8K test split differs from the published review source")
    return [json.loads(line) for line in payload.splitlines()]


def numbers(record):
    response = record["training_example"]["conversations"][1]["value"]
    return response.rsplit("#### ", 1)[1]


def training_trace(cases, directory, rollout_path, teacher, trace_repairs):
    payload = rollout_path.read_bytes()
    source_records = [json.loads(line) for line in payload.splitlines()]
    rollouts = {row["id"]: row for row in source_records}
    digest = sha(payload)
    traces = {}
    for arm, pack in cases.items():
        previous = read_json(directory / f"{arm}-before.json")
        repaired = read_json(directory / f"{arm}-after.json")
        changes = []
        batch = trace_repairs(
            directory / "feedback" / "one-shot",
            teacher,
            candidate_sha256=pack["candidate_sha256"],
            sample_ids=(row["id"] for row in previous),
        )
        for old, new, trace in zip(previous, repaired, batch, strict=True):
            [change] = trace["training"]["changes"]
            if change["before"]["record"] != old or change["after"]["record"] != new:
                raise ValueError(f"Export differs from archived training lineage for {arm}/{old['id']}")
            if old == new:
                continue
            source = old["source"]
            raw = rollouts[old["id"]]
            if (
                old["id"] != new["id"] or old["position"] != new["position"]
                or source != new["source"] or source["rollout_sha256"] != digest
                or source["row"] != raw["source_row"] or numbers(old) != raw["final"]
                or numbers(new) != raw["target"]
            ):
                raise ValueError(f"Training repair does not match the published rollout: {old['id']}")
            changes.append({
                "id": old["id"], "position": old["position"], "source_row": source["row"],
                "original_final": raw["final"], "repaired_final": raw["target"],
                "teacher_evidence_sha256": new["repair_evidence_sha256"],
            })
        if [change["id"] for change in changes] != pack["corrected_target_ids"]:
            raise ValueError(f"Unexpected edited rows for {arm}")
        traces[arm] = {
            "rows": len(previous), "unchanged": len(previous) - len(changes), "changes": changes,
            "parent_sha256": pack["parent_sha256"], "repair_sha256": pack["candidate_sha256"],
            "trace_sha256": sha((json.dumps(batch, sort_keys=True, ensure_ascii=False) + "\n").encode()),
        }
    return traces


def reject_changed_export(script, env, replay):
    path = replay / "clean-after.json"
    original_bytes = path.read_bytes()
    changed = json.loads(original_bytes)
    dialogue = changed[0]["training_example"]["conversations"]
    dialogue[0]["value"] += "\nThis line was added after review."
    try:
        path.write_text(json.dumps(changed), encoding="utf-8")
        result = child(script, env, "--replay", replay, "--verify-only")
    finally:
        path.write_bytes(original_bytes)
    if result.returncode == 0 or result.stdout.strip() or "clean-after export differs" not in result.stderr:
        raise ValueError("A same-ID prompt change was not rejected by the training-export check")
    return {"case": "changed prompt with the same sample ID", "rejected": True}


def replay(stem, curation, output, test_split):
    env = dict(os.environ, PYTHONPATH=str(curation), PYTHONUTF8="1")
    env.pop("PYTHONOPTIMIZE", None)
    experiment = stem / EXPERIMENT
    output.mkdir(parents=True)
    run = output / "replay"
    require_success(child(experiment / "replay_training_repair.py", env, "--output", run))
    verifier = experiment / "check_training_repair_delivery.py"
    verified = child(verifier, env, "--replay", run, "--verify-only")
    require_success(verified)
    exports = json.loads(verified.stdout)
    published = read_json(experiment / "curation-lineage/training-repair/training-export-verification.json")
    expected = {key: published[key] for key in ("repair_replay_sha256", "verified_exports")}
    if exports != expected:
        raise ValueError("The four exported training files differ from the published receipt")
    repaired = read_json(run / "repair-replay.json")
    sys.path.insert(0, str(curation))
    try:
        from curation_lab.comparison_feedback import trace_feedback
        from curation_lab.training_repair import trace_repairs

        trace = trace_feedback(run / "feedback" / "one-shot", repaired["review_case"], **repaired["feedback"])
    finally:
        sys.path.pop(0)

    source = trace["evidence"]["source"]
    original = read_test_split(test_split, source["split_sha256"])[source["row"]]
    reference_final = original["answer"].rsplit("#### ", 1)[1]
    if original["question"] != trace["review"]["question"] or reference_final != trace["evidence"]["reference_answer"]:
        raise ValueError("The archived review case differs from the original held-out question")
    negative_control = reject_changed_export(verifier, env, run)
    restored = child(verifier, env, "--replay", run, "--verify-only")
    require_success(restored)
    if json.loads(restored.stdout) != expected:
        raise ValueError("The export verification changed after restoring the control file")
    report = {
        "revisions": {"stem_data_lab": STEM[1], "llm_data_curation_lab": CURATION[1]},
        "evaluation_case": {
            "id": repaired["review_case"], "source": source, "question": original["question"],
            "reference_final": reference_final, "pack_links": trace["evidence"]["links"],
            "verdict_by_pack": {
                pack: trace["feedback"]["verdicts"][response] for response, pack in trace["evidence"]["arms"].items()
            },
        },
        "review": repaired["feedback"],
        "independent_human_judgments": repaired["independent_human_judgments"],
        "training_packs": training_trace(
            repaired["arms"],
            run,
            stem / ROLLOUTS,
            (stem / ROLLOUTS).parent / "terminal-repair/teacher/repairs",
            trace_repairs,
        ),
        "verified_exports": exports["verified_exports"],
        "negative_control": negative_control,
    }
    (output / "review-case.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    print(f"Verified four exports and two historical packs for {repaired['review_case']}.")
    for name, pack in report["training_packs"].items():
        print(f"  {name}: {len(pack['changes'])}/{pack['rows']} repaired rows")
    print(f"Saved the source trace and verification results under {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stem-checkout", type=Path)
    parser.add_argument("--curation-checkout", type=Path)
    parser.add_argument("--test-split", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="stem-repair-sources-") as work:
        root = Path(work)
        stem = checkout(root / "stem", *STEM, args.stem_checkout)
        curation = checkout(root / "curation", *CURATION, args.curation_checkout)
        replay(stem, curation, args.output.resolve(), args.test_split)
