"""Inject one test-only worker exit after a physical Parquet write."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", type=Path)
parser.add_argument(
    "--task-error",
    action="store_true",
    help="inject a retriable task error instead of exiting the worker",
)
args = parser.parse_args()
path = args.runtime / "ray/data/_internal/datasource/parquet_datasink.py"
text = path.read_text(encoding="utf-8")
needle = '        logger.debug(f"Writing {filename} file to {self.path}.")'
if text.count(needle) != 1 or "bundle_test_fault_marker" in text:
    parser.error("expected a pristine Parquet writer in a disposable runtime")
hook = """            marker_root = self._data_context.get_config("bundle_test_fault_marker")
            if marker_root is not None and ctx.task_idx == 0:
                import json
                import os

                import ray

                attempt = json.dumps({
                    "filename": filename,
                    "task_id": str(ray.get_runtime_context().get_task_id()),
                    "pid": os.getpid(),
                })
                marker = Path(marker_root)
                try:
                    with marker.open("x", encoding="utf-8") as stream:
                        stream.write(attempt)
                except FileExistsError:
                    Path(str(marker) + ".retried").write_text(attempt, encoding="utf-8")
                else:
                    os._exit(97)

"""
if args.task_error:
    hook = hook.replace(
        "                    os._exit(97)",
        '                    raise ray.exceptions.RaySystemError("synthetic failure after write")',
    )
path.write_text(text.replace(needle, hook + needle), encoding="utf-8", newline="\n")
