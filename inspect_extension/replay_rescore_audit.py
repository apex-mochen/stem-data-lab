"""Audit persisted append and overwrite rescoring of the native GSM8K logs."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal

import inspect_ai
from inspect_ai import score
from inspect_ai.log import EvalLog, read_eval_log, write_eval_log
from inspect_ai.scorer import Score
from stem_trajectory import tool_execution_trajectory
from stem_trajectory.rescore_audit import audit_rescore


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode_score(result: Score) -> str:
    # Serializing produces a comparable value for unscored rows represented by NaN.
    return json.dumps(result.model_dump(mode="json"), sort_keys=True)


def verify_scores(before: EvalLog, after: EvalLog, action: str) -> int:
    assert before.samples is not None and after.samples is not None
    originals = {(sample.id, sample.epoch): sample.scores for sample in before.samples}
    assert set(originals) == {(sample.id, sample.epoch) for sample in after.samples}
    for sample in after.samples:
        original = originals[(sample.id, sample.epoch)]
        updated = sample.scores
        assert original and updated
        assert list(original) == ["tool_execution_trajectory"]
        [old_key] = original
        if action == "append":
            [new_key] = set(updated) - {old_key}
            assert encode_score(updated[old_key]) == encode_score(original[old_key])
            assert len(updated) == 2
        else:
            assert list(updated) == [old_key]
            new_key = old_key
        assert encode_score(updated[new_key]) == encode_score(original[old_key]), (
            sample.id
        )
    assert not before.stats.model_usage and not after.stats.model_usage
    return len(originals)


def replay(
    source: Path,
    log: EvalLog,
    destination: Path,
    action: Literal["append", "overwrite"],
    *,
    streaming: bool,
) -> dict:
    if streaming:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "inspect_ai",
                "score",
                str(source),
                "--scorer",
                "stem_trajectory/tool_execution_trajectory",
                "-S",
                "tool=calculator",
                "--action",
                action,
                "--stream",
                "2",
                "--display",
                "none",
                "--output-file",
                str(destination),
            ],
            check=True,
        )
    else:
        rescored = score(
            log, tool_execution_trajectory("calculator"), action=action, display="none"
        )
        write_eval_log(rescored, destination)
    updated = read_eval_log(destination, resolve_attachments=True)
    return {
        "scores_matched": verify_scores(log, updated, action),
        **audit_rescore(log, updated),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("injected_retry", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--streaming-cli", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True)
    revision = None
    if git := shutil.which("git"):
        package = Path(inspect_ai.__file__).resolve()
        tracked = subprocess.run(
            [
                git,
                "-C",
                str(package.parent),
                "ls-files",
                "--error-unmatch",
                package.name,
            ],
            capture_output=True,
            check=False,
        )
        if tracked.returncode == 0:
            revision = subprocess.check_output(
                [git, "-C", str(package.parent), "rev-parse", "HEAD"], text=True
            ).strip()
    cases = {}
    for name, path in (
        ("control", args.control),
        ("injected_retry", args.injected_retry),
    ):
        digest = file_digest(path)
        log = read_eval_log(path, resolve_attachments=True)
        assert audit_rescore(log, log)["preserved"]
        runs = {}
        for engine in (
            ("python", "streaming_cli") if args.streaming_cli else ("python",)
        ):
            for action in ("append", "overwrite"):
                label = f"{engine}_{action}"
                destination = args.output_dir / f"{name}-{label}.eval"
                runs[label] = replay(
                    path, log, destination, action, streaming=engine == "streaming_cli"
                )
        assert digest == file_digest(path)
        cases[name] = {
            "input_sha256": digest,
            "input_unchanged": True,
            "identical_log_control": True,
            "runs": runs,
        }
    result = {
        "inspect_git_revision": revision,
        "python_version": sys.version.split()[0],
        "cases": cases,
    }
    (args.output_dir / "receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
