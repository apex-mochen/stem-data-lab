"""Reapply the existing adaptive-wait patches to the pinned Ray modules."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from make_policies import make_policies

SCHEDULER_SHA = "f529a0bde353790aa289e11b0e52bad0bc2db1413fb9093544e6b9cdd15d0b59"
METRICS_SHA = "e5e3fadf5bf84873074b29cb7e00587a3a5ea29ef53d8a4bef205582bd446327"
WAIT_ROOT = Path(__file__).resolve().parent.parent


def apply_chain(data, patches):
    with TemporaryDirectory() as directory:
        source = Path(directory) / "module.py"
        source.write_bytes(data)
        for patch in patches:
            _, _, hunks = patch.read_text(encoding="utf-8").split("\n", 2)
            diff = "--- a/module.py\n+++ b/module.py\n" + hunks
            subprocess.run(
                ["git", "apply", "-"],
                input=diff.encode("utf-8"),
                cwd=directory,
                check=True,
            )
        return source.read_bytes()


def main(runtime, output):
    root = runtime / "ray" / "data" / "_internal" / "execution"
    scheduler = (root / "streaming_executor_state.py").read_bytes()
    metrics = (root / "interfaces" / "op_runtime_metrics.py").read_bytes()
    if (
        hashlib.sha256(scheduler).hexdigest() != SCHEDULER_SHA
        or hashlib.sha256(metrics).hexdigest() != METRICS_SHA
    ):
        raise ValueError("Expected the unmodified modules from the pinned Ray nightly")
    output.mkdir()
    (output / "baseline.py").write_bytes(scheduler)
    (output / "baseline_metrics.py").write_bytes(metrics)
    make_policies(output / "baseline.py", output)
    (output / "adaptive.py").write_bytes(
        apply_chain(
            scheduler,
            [
                WAIT_ROOT / part / "scheduler.patch"
                for part in ("adaptive", "lazy", "single-pass")
            ],
        )
    )
    (output / "adaptive_metrics.py").write_bytes(
        apply_chain(
            metrics,
            [
                WAIT_ROOT / part / "worker-metrics.patch"
                for part in ("adaptive", "lazy")
            ],
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.runtime, args.out)
