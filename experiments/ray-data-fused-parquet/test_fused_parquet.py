import pytest
from ray.data._internal.datasource.parquet_datasink import ParquetDatasink
from ray.data._internal.logical.operators import InputData, Write
from ray.data._internal.logical.rules.bundle_expression_inputs import (
    _can_bundle_fused_parquet_write,
)
from ray.data._internal.savemode import SaveMode
from ray.data.datasource.filename_provider import FilenameProvider


class CustomFilenameProvider(FilenameProvider):
    pass


@pytest.mark.parametrize(
    "options,eligible",
    [
        ({}, True),
        ({"partition_cols": ["id"]}, False),
        ({"min_rows_per_file": 100}, False),
        ({"max_rows_per_file": 100}, False),
        ({"min_bytes_per_file": 100}, False),
        ({"mode": SaveMode.OVERWRITE}, False),
        ({"filename_provider": CustomFilenameProvider()}, False),
    ],
)
def test_fused_parquet_scope(tmp_path, options, eligible):
    sink = ParquetDatasink(str(tmp_path), **options)
    write = Write(sink, input_dependencies=[InputData([])])
    assert _can_bundle_fused_parquet_write(write) is eligible
