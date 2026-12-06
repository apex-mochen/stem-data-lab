"""Compare repeated verified candidate lookups on actual Analyzer packages."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from statistics import median
import tempfile
from time import perf_counter
from unittest.mock import patch

from ade.tasks.data_selection.candidate_lookup import (
    lookup_candidates,
    open_candidate_lookup,
)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def artifact(experiment, descriptor):
    return experiment.joinpath(*PurePosixPath(descriptor["path"]).parts[1:])


def read_pages(experiment, pin, pages, mode):
    if mode == "one_shot":
        return [
            lookup_candidates(experiment, page, manifest_sha256=pin) for page in pages
        ]
    with open_candidate_lookup(experiment, manifest_sha256=pin) as read:
        return [read(page) for page in pages]


def timed_pages(experiment, pin, pages, repeats):
    results = {"one_shot": [], "session": []}
    for iteration in range(repeats):
        order = (
            ("one_shot", "session") if iteration % 2 == 0 else ("session", "one_shot")
        )
        for mode in order:
            start = perf_counter()
            output = read_pages(experiment, pin, pages, mode)
            elapsed = perf_counter() - start
            if [[row["record_id"] for row in page] for page in output] != pages:
                raise AssertionError("Candidate lookup changed requested IDs or order")
            raw = json.dumps(
                output, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
            results[mode].append({"seconds": elapsed, "result_sha256": digest(raw)})
    return results


def benchmark(experiment, repeats):
    raw = (experiment / "manifest.json").read_bytes()
    pin = digest(raw)
    manifest = json.loads(raw)
    catalog = json.loads((experiment / "evidence-catalog.json").read_bytes())
    if catalog["source_manifest_binding"] != manifest["source_manifest_binding"]:
        raise ValueError("The published candidate catalog does not bind this manifest")
    (selected,) = (
        item for item in catalog["pools"] if item["pool_id"] == "selected_examples"
    )
    keys = [row["candidate_record_id"] for row in selected["candidate_relations"]]
    if len(keys) != 384 or len(set(keys)) != len(keys):
        raise ValueError("Expected the real 384-row Analyzer selection")
    # Each page repeats its first ID, as can happen when adjacent views overlap.
    pages = [keys[i : i + 8] + keys[i : i + 1] for i in range(0, len(keys), 8)]
    (pool,) = (
        item for item in manifest["artifacts"] if item["kind"] == "candidate_pool"
    )
    (index,) = (
        item for item in manifest["artifacts"] if item["kind"] == "candidate_pool_index"
    )
    index_path = artifact(experiment, index).resolve()
    results = timed_pages(experiment, pin, pages, repeats)
    if len({run["result_sha256"] for runs in results.values() for run in runs}) != 1:
        raise AssertionError("One-shot and session results differ")

    raw_read = Path.read_bytes
    index_bytes_read = {}
    for mode in results:
        sizes = []

        def track_index(path):
            data = raw_read(path)
            if path == index_path:
                sizes.append(len(data))
            return data

        with patch.object(Path, "read_bytes", track_index):
            read_pages(experiment, pin, pages, mode)
        index_bytes_read[mode] = sum(sizes)
        count = len(pages) if mode == "one_shot" else 1
        if sizes != [index["size_bytes"]] * count:
            raise AssertionError("Unexpected index I/O")
    return {
        "manifest_sha256": pin,
        "pool_rows": pool["record_count"],
        "index_bytes": index["size_bytes"],
        "pages": len(pages),
        "requested_rows": sum(map(len, pages)),
        "index_bytes_read": index_bytes_read,
        "median_seconds": {
            mode: median(run["seconds"] for run in runs)
            for mode, runs in results.items()
        },
        "runs": results,
    }, keys


def expect_rejection(action, expected):
    try:
        action()
    except ValueError as error:
        if expected in str(error):
            return
        raise
    raise AssertionError(f"Expected rejection: {expected}")


def controls(experiment, ids, parent):
    with tempfile.TemporaryDirectory(dir=parent, prefix="lookup-controls-") as scratch:
        root = Path(scratch)
        raw = (experiment / "manifest.json").read_bytes()
        pin = digest(raw)
        manifest = json.loads(raw)
        for descriptor in manifest["artifacts"]:
            if descriptor["kind"] not in {"candidate_pool", "candidate_pool_index"}:
                continue
            target = artifact(root, descriptor)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifact(experiment, descriptor), target)
            if descriptor["kind"] == "candidate_pool":
                pool_path = target
            else:
                index_path = target
        manifest_file = root / "manifest.json"
        manifest_file.write_bytes(raw)
        reference = lookup_candidates(root, ids, manifest_sha256=pin)

        with open_candidate_lookup(root, manifest_sha256=pin) as read:
            manifest_file.write_bytes(raw + b"\n")
            if read(ids) != reference:
                raise AssertionError("A session's accepted manifest changed")
            expect_rejection(
                lambda: lookup_candidates(root, ids, manifest_sha256=pin),
                "manifest differs",
            )
            index = json.loads(index_path.read_bytes())
            row_offset = index["records"][ids[0]]["offset"]
            with pool_path.open("r+b") as stream:
                stream.seek(row_offset)
                first = stream.read(1)
                stream.seek(row_offset)
                stream.write(b"[")
            try:
                expect_rejection(lambda: read(ids), "Candidate record digest mismatch")
            finally:
                with pool_path.open("r+b") as stream:
                    stream.seek(row_offset)
                    stream.write(first)

        manifest_file.write_bytes(raw)
        original_index = index_path.read_bytes()
        index_path.write_bytes(original_index + b"\n")
        expect_rejection(
            lambda: lookup_candidates(root, ids, manifest_sha256=pin),
            "index bytes differ",
        )
        manifest["artifacts"] = [
            item
            for item in manifest["artifacts"]
            if item["kind"] != "candidate_pool_index"
        ]
        legacy = json.dumps(manifest).encode()
        manifest_file.write_bytes(legacy)
        with open_candidate_lookup(root, manifest_sha256=digest(legacy)) as read:
            if read(ids) != reference or read(ids[::-1]) != reference[::-1]:
                raise AssertionError(
                    "Historical packages lost repeated seek-safe lookup"
                )
        return {
            "changed_manifest_rejected": True,
            "edited_requested_row_rejected": True,
            "changed_index_rejected": True,
            "legacy_sequential_lookups_verified": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gsm8k", "openthoughts", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Provide at least one paired run")
    gsm8k, ids = benchmark(args.gsm8k.resolve(), args.repeats)
    openthoughts, _ = benchmark(args.openthoughts.resolve(), args.repeats)
    report = {
        "gsm8k": gsm8k,
        "openthoughts": openthoughts,
        "controls": controls(
            args.gsm8k.resolve(), ids[:3], args.output.resolve().parent
        ),
    }
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    for name in ("gsm8k", "openthoughts"):
        print(name, report[name]["median_seconds"], report[name]["index_bytes_read"])
