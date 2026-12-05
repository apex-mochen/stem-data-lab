"""Exercise reading exact candidate ranges, legacy scans and changed bytes."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from ade.tasks.data_selection.candidate_lookup import lookup_candidates


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "experiment"
        artifacts = root / "artifacts"
        artifacts.mkdir(parents=True)
        manifest = root / "manifest.json"
        candidate = artifacts / "candidate_pool.jsonl"
        index_file = artifacts / "candidate_pool.index.json"
        rows = [{"record_id": "a", "question": "问题 \u2028 1", "response": "alpha"},
                {"record_id": "b", "question": "问题 \u2029 2", "response": "bravo"}]
        parts = [(json.dumps(row, ensure_ascii=False) + "\r\n").encode() for row in rows]
        content = b"".join(parts)
        candidate.write_bytes(content)
        pool_binding = {"sha256": sha(content), "size_bytes": len(content), "record_count": 2}
        pool = pool_binding | {"kind": "candidate_pool", "path": "experiment/artifacts/candidate_pool.jsonl"}
        entries = {row["record_id"]: {"offset": sum(len(p) for p in parts[:i]),
                                      "size_bytes": len(parts[i]), "sha256": sha(parts[i])}
                   for i, row in enumerate(rows)}
        index = {"schema_version": "ade.sft_candidate_index.v1", "candidate_pool": pool_binding, "records": entries}

        def set_index(data):
            payload = json.dumps(data).encode()
            index_file.write_bytes(payload)
            descriptor = {
                "kind": "candidate_pool_index", "path": "experiment/artifacts/candidate_pool.index.json",
                "sha256": sha(payload), "size_bytes": len(payload),
            }
            manifest.write_text(json.dumps({"artifacts": [pool, descriptor]}), encoding="utf-8")

        def fail(message, ids=("a",)):
            try:
                lookup_candidates(root, list(ids))
            except ValueError as error:
                assert message in str(error), error
            else:
                raise AssertionError("Unexpected candidate lookup success")

        manifest.write_text(json.dumps({"artifacts": [pool]}), encoding="utf-8")
        assert lookup_candidates(root, ["b", "a", "b"]) == [rows[1], rows[0], rows[1]]
        candidate.write_bytes(content.replace(b"alpha", b"Alpha"))
        fail("digest or record count")
        candidate.write_bytes(content)
        set_index(index)
        assert lookup_candidates(root, ["b", "a", "b"]) == [rows[1], rows[0], rows[1]]
        fail("Unknown candidate", ("a", "unknown"))
        test_cli = subprocess.run(
            [sys.executable, "-m", "ade.tasks.data_selection.candidate_lookup", "--experiment", str(root),
             "--record-id", "a", "--record-id", "unknown"], capture_output=True, check=False,
        )
        assert test_cli.returncode == 1 and not test_cli.stdout and b"Unknown candidate" in test_cli.stderr
        candidate.write_bytes(content.replace(b"alpha", b"Alpha"))
        fail("Candidate record digest mismatch")
        candidate.write_bytes(content)
        index_file.write_bytes(index_file.read_bytes().replace(b'"offset": 0', b'"offset": 1'))
        fail("index bytes differ")
        set_index(index | {"candidate_pool": pool_binding | {"sha256": "0" * 64}})
        fail("index binding differs")
        set_index(index | {"records": entries | {"a": entries["a"] | {"offset": -1}}})
        fail("Invalid candidate byte range")
        set_index(index | {"records": entries | {"a": entries["b"]}})
        fail("Candidate record identity mismatch")
    print("Verified reordered and repeated IDs, legacy scan, and seven integrity/error cases.")


if __name__ == "__main__":
    main()
