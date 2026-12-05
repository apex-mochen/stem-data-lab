"""Validate all real Engine index entries against their published byte boundaries."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, nargs="+")
    for build in parser.parse_args().build:
        data = json.loads((build / "build.json").read_bytes())
        root = Path(data["experiment"])
        manifest = json.loads((root / "manifest.json").read_bytes())

        def artifact(kind):
            item = next(item for item in manifest["artifacts"] if item.get("kind") == kind)
            return root.joinpath(*PurePosixPath(item["path"]).parts[1:]), item

        pool, descriptor = artifact("candidate_pool")
        index, _ = artifact("candidate_pool_index")
        index_data = json.loads(index.read_bytes())
        entries = index_data["records"]
        offset = 0
        with pool.open("rb") as stream:
            for raw in stream:
                identifier = json.loads(raw)["record_id"]
                bound = entries[identifier]
                assert bound == {"offset": offset, "size_bytes": len(raw),
                                 "sha256": hashlib.sha256(raw).hexdigest()}
                offset += len(raw)
        assert offset == descriptor["size_bytes"] and len(entries) == descriptor["record_count"]
        print(f"{build.name}: {len(entries)} actual record offsets and hashes verified")


if __name__ == "__main__":
    main()
