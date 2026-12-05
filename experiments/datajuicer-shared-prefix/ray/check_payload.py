"""Verify Ray can reconstruct logical Arrow rows after the source files disappear."""

import gc
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from datasets import Dataset, load_from_disk
import pyarrow.parquet as pq
import ray

from data_juicer.core.executor.branch_executor import _common_payload, _dataset_from_payload


def extract(payload):
    dataset = _dataset_from_payload(payload)
    return dataset.to_list(), dataset.features.to_dict()


if __name__ == "__main__":
    table = pq.read_table(sys.argv[1], columns=["row_id", "text"])
    indices = [101, 1, 101, 8191]
    expected = table.take(indices).to_pylist()
    with ray.init(num_cpus=2, include_dashboard=False):
        with TemporaryDirectory() as temporary:
            location = Path(temporary) / "mapped"
            Dataset(table).save_to_disk(location)
            mapped = load_from_disk(location).select(indices)
            if mapped._indices is None or not mapped.cache_files:
                raise RuntimeError("Expected memory-mapped rows with a noncontiguous index")
            features = mapped.features.to_dict()
            ref = ray.put(_common_payload(mapped))
            del mapped
            gc.collect()
        assert not location.exists()
        result, result_features = ray.get(ray.remote(extract).remote(ref))
        assert result == expected and result_features == features
    print(json.dumps({"rows": len(result), "duplicate_preserved": True, "source_removed": True, "schema_equal": True}))
