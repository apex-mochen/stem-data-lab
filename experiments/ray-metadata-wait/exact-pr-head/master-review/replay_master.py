"""Run the actor-only fixture on the pinned master wheel's own metadata code."""

import argparse
from hashlib import sha1
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import ray


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import main as replay  # noqa: E402


def main(args):
    manifest = json.loads((HERE / "review-manifest.json").read_text(encoding="utf-8"))
    assert ray.__commit__ == manifest["revision"]
    key = "python/ray/data/_internal/execution/resource_bank.py"
    bank = Path(ray.__file__).parent / "data/_internal/execution/resource_bank.py"
    raw = bank.read_bytes()
    blob = sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    expected = (
        manifest["original_resource_bank_blob"]
        if args.estimate == "original"
        else manifest["candidate_source_blobs"][key]
    )
    assert blob == expected, (blob, expected)
    worker_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if str(HERE.parent) not in worker_paths:
        worker_paths.append(str(HERE.parent))
        os.environ["PYTHONPATH"] = os.pathsep.join(path for path in worker_paths if path)
    # The replay's "base" selector verifies the original metadata module blobs.
    replay(SimpleNamespace(
        variant="base",
        backend="actor-only",
        shards=args.shards,
        output=args.output,
        delays=(0,),
        object_store_mib=384,
        datasource_v1=False,
        profile_actors=True,
        consumer_delay_ms=0,
    ), runtime_commit=manifest["revision"])
    path = args.output / "receipt.json"
    receipt = json.loads(path.read_bytes())
    del receipt["ray_base"], receipt["pr_head"]
    receipt.update({"runtime_revision": ray.__commit__, "resource_bank_blob": blob, "estimate": args.estimate})
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--estimate", required=True, choices=("original", "operator-target"))
    main(parser.parse_args())
