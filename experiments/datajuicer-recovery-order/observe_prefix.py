"""CLI entry with a diagnostic capture at the checkpoint/suffix boundary."""

import json
import os
from pathlib import Path

from data_juicer.core.executor.ray_executor_partitioned import PartitionedRayExecutor
from tools.process_data import main


original = PartitionedRayExecutor._process_merged


def capture(executor, dataset, ops):
    # Reuse this exact stream for the suffix. Reading a second lazy plan would
    # rerun the checkpoint stages and could change their delivery order.
    prefix = dataset.materialize()
    ids = [row["row_id"] for row in prefix.select_columns(["row_id"]).iter_rows()]
    Path(os.environ["DJ_PREFIX_TRACE"]).write_text(json.dumps(ids) + "\n", encoding="utf-8")
    return original(executor, prefix, ops)


if __name__ == "__main__":
    PartitionedRayExecutor._process_merged = capture
    main()
