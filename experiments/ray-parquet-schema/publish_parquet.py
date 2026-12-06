"""Publish a flat local Parquet training export after checking every footer."""

from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import pyarrow.parquet as pq


def publish_local_parquet(dataset, destination, *, schema, expected_rows):
    """Write to a sibling staging directory and publish it in one rename.

    All cooperating writers use the lock beside the destination. The caller
    provides the declared Arrow schema and the expected number of records.
    """
    destination = Path(destination).absolute()
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    if expected_rows <= 0:
        raise ValueError("Expected a nonempty training export")
    with FileLock(parent / f".{destination.name}.lock", timeout=0):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        with TemporaryDirectory(prefix=f".{destination.name}-", dir=parent) as temporary:
            staging = Path(temporary) / "parquet"
            dataset.write_parquet(str(staging), schema=schema, compression="zstd")
            files = sorted(staging.glob("*.parquet"))
            rows = 0
            for file in files:
                footer = pq.read_metadata(file)
                if not footer.schema.to_arrow_schema().equals(schema):
                    raise ValueError(f"Unexpected schema in {file.name}")
                rows += footer.num_rows
            if rows != expected_rows:
                raise ValueError(f"Expected {expected_rows} rows but wrote {rows}")
            staging.rename(destination)
    return {"files": len(files), "rows": rows}
