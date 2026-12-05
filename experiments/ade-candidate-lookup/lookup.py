"""Compare verified scan and indexed candidate lookup on actual Analyzer inputs."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from time import perf_counter

from ade.tasks.data_selection.candidate_lookup import lookup_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = json.loads((args.build / "build.json").read_bytes())
    root = Path(values.pop("experiment"))
    query = values["query"]
    start = perf_counter()
    rows = lookup_candidates(root, query)
    elapsed = perf_counter() - start
    assert [r["record_id"] for r in rows] == query
    serialized = (json.dumps(rows, sort_keys=True) + "\n").encode()
    bytes_read = values["pool_bytes"]
    if values["index_bytes"]:
        manifest = json.loads((root / "manifest.json").read_bytes())
        descriptor = next(a for a in manifest["artifacts"] if a["kind"] == "candidate_pool_index")
        location = root.joinpath(*PurePosixPath(descriptor["path"]).parts[1:])
        index = json.loads(location.read_bytes())
        bytes_read = sum(index["records"][item]["size_bytes"] for item in set(query)) + values["index_bytes"]
    result = values | {
        "lookup_seconds": elapsed, "candidate_evidence_bytes": bytes_read,
        "result_sha256": hashlib.sha256(serialized).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"lookup in {elapsed:.4f}s; {bytes_read} candidate/index bytes")


if __name__ == "__main__":
    main()
