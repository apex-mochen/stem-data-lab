"""Verify quota, seed, input order and failure parity against the original implementation."""
import argparse
import hashlib
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from ade.tasks.contracts import BaselineArtifactRequest
from ade.tasks.data_selection.baseline import build_baseline


def observe(fn, request):
    try:
        return fn(request).content
    except ValueError as error:
        return type(error).__name__, str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    spec = spec_from_file_location("original_baseline", args.base / "ade/tasks/data_selection/baseline.py")
    baseline = module_from_spec(spec)
    spec.loader.exec_module(baseline)
    count = 0
    with TemporaryDirectory() as temp:
        path = Path(temp) / "pool.jsonl"
        for size in (1, 2, 17, 42):
            source = ('{"text":"multilingual λ 中文"}\n \n' * size).encode()
            path.write_bytes(source)
            data = {
                "fixed_training_data": str(path), "pool_size": size,
                "fixed_training_data_sha256": hashlib.sha256(source).hexdigest(),
            }
            for seed in (*range(12), -23, 2**53):
                for quota in (*range(1, size + 2), 0, True):
                    request = BaselineArtifactRequest({"data": data, "select_size": quota}, seed)
                    assert observe(baseline.build_baseline, request) == observe(build_baseline, request)
                    count += 1
            for invalid in (data | {"pool_size": size + 1},
                            data | {"fixed_training_data_sha256": "0" * 64}):
                request = BaselineArtifactRequest({"data": invalid, "select_size": 1}, 13)
                assert observe(baseline.build_baseline, request) == observe(build_baseline, request)
                count += 1
    print(f"{count} exact parity cases")


if __name__ == "__main__":
    main()
