"""Record valid installed Ray bytecode and materialize matched cache controls."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import py_compile
import struct
import sys


def usable_caches(package):
    valid = set()
    counts = Counter()
    for candidate in package.rglob(f"*.{sys.implementation.cache_tag}.pyc"):
        try:
            source = Path(importlib.util.source_from_cache(str(candidate)))
        except ValueError:
            continue
        with candidate.open("rb") as stream:
            header = stream.read(16)
        if len(header) != 16 or header[:4] != importlib.util.MAGIC_NUMBER or not source.is_file():
            counts["other"] += 1
            continue
        flags, = struct.unpack("<I", header[4:8])
        if flags & 1:
            matched = importlib.util.source_hash(source.read_bytes()) == header[8:16]
            kind = "hash"
        else:
            stat = source.stat()
            matched = struct.unpack("<II", header[8:16]) == (int(stat.st_mtime) & 0xFFFFFFFF, stat.st_size)
            kind = "timestamp"
        counts[f"{'matching' if matched else 'stale'}_{kind}"] += 1
        if matched:
            valid.add(source.relative_to(package).as_posix())
    return dict(counts), valid


def capture(baseline, candidate):
    left_counts, left_set = usable_caches(baseline / "ray")
    right_counts, right_set = usable_caches(candidate / "ray")
    return {
        "python_cache_tag": sys.implementation.cache_tag,
        "baseline_counts": left_counts,
        "candidate_counts": right_counts,
        "shared_sources": sorted(left_set & right_set),
        "baseline_only_sources": sorted(left_set - right_set),
        "candidate_only_sources": sorted(right_set - left_set),
    }


def compile_profile(package, prefix, sources):
    package = package.resolve()
    sys.pycache_prefix = str(prefix.resolve())
    for relative in sources:
        source = (package / relative).resolve()
        if not source.is_relative_to(package) or source.suffix != ".py":
            raise ValueError(f"Not a Python source in the Ray package: {relative}")
        py_compile.compile(str(source), doraise=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    snapshot = modes.add_parser("capture")
    for key in ("baseline", "candidate", "output"):
        snapshot.add_argument(key, type=Path)
    prepare = modes.add_parser("prepare")
    for key in ("package", "manifest", "output"):
        prepare.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        result = capture(args.baseline, args.candidate)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        manifest = json.loads(args.manifest.read_bytes())
        if manifest["python_cache_tag"] != sys.implementation.cache_tag:
            raise ValueError("The recorded bytecode profiles need the same Python cache tag")
        shared = manifest["shared_sources"]
        compile_profile(args.package, args.output / "cache-baseline", shared + manifest["baseline_only_sources"])
        compile_profile(args.package, args.output / "cache-candidate", shared + manifest["candidate_only_sources"])


if __name__ == "__main__":
    cli()
