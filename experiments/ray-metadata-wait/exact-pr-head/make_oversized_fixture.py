"""Make a copy of the CC-News inputs with one row larger than the block target."""

from pathlib import Path
from shutil import copyfile
import sys

import pyarrow as pa
import pyarrow.parquet as parquet


shards, output = map(Path, sys.argv[1:])
paths = sorted(shards.glob("*.parquet"))
if len(paths) != 8:
    raise ValueError("Expected the eight original shards")
output.mkdir()
first, *rest = paths
table = parquet.read_table(first)
index = table.column_names.index("text")
field = table.schema.field(index)
texts = table.column(index).to_pylist()
texts[0] += "\n" + "x" * (3 << 20)
parquet.write_table(table.set_column(index, field, pa.array(texts, type=field.type)), output / first.name)
for path in rest:
    copyfile(path, output / path.name)
