"""Instrument a disposable runtime copy with a one-shot post-write I/O error."""

import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime", type=Path)
args = parser.parse_args()
path = args.runtime / "ray/data/_internal/datasource/parquet_datasink.py"
text = path.read_text(encoding="utf-8")
needle = '        logger.debug(f"Writing {filename} file to {self.path}.")'
if text.count(needle) != 1 or "bundle_test_fault_marker" in text:
    parser.error("expected a pristine Parquet writer in the runtime copy")
hook = """            marker_root = self._data_context.get_config("bundle_test_fault_marker")
            if marker_root is not None and ctx.task_idx == 0:
                marker = Path(marker_root)
                try:
                    with marker.open("x", encoding="utf-8") as stream:
                        stream.write(filename)
                except FileExistsError:
                    Path(str(marker) + ".retried").write_text(filename, encoding="utf-8")
                else:
                    raise OSError("synthetic post-write retry for fused Parquet")

"""
path.write_text(text.replace(needle, hook + needle), encoding="utf-8", newline="\n")
