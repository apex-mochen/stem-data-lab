"""Select a non-overlapping CC-News slice for a second DDP workload."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TUNING_ROWS = 4096
START = 8192
HOLDOUT_ROWS = 4096


def ordered_sha(texts):
    digest = hashlib.sha256()
    for text in texts:
        raw = text.encode("utf8")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def select_holdout(source, destination, receipt):
    all_rows = pq.read_table(source, columns=["text"])["text"].to_pylist()
    tuning = all_rows[:TUNING_ROWS]
    tuning_texts = set(tuning)
    selected = []
    seen = tuning_texts.copy()
    duplicates = 0
    last_index = None
    for index, text in enumerate(all_rows[START:], START):
        if text in seen:
            duplicates += 1
            continue
        selected.append(text)
        seen.add(text)
        if len(selected) == HOLDOUT_ROWS:
            last_index = index
            break
    if len(selected) != HOLDOUT_ROWS:
        raise ValueError("the pinned source has too few distinct holdout texts")
    result = {
        "full_ordered_text_sha256": ordered_sha(all_rows),
        "tuning_ordered_text_sha256": ordered_sha(tuning),
        "holdout_ordered_text_sha256": ordered_sha(selected),
        "tuning_rows": TUNING_ROWS,
        "holdout_rows": HOLDOUT_ROWS,
        "first_examined_row": START,
        "last_examined_row": last_index,
        "exact_duplicates_skipped": duplicates,
        "exact_tuning_overlap_rows": len(tuning_texts.intersection(selected)),
    }
    with destination.open("xb") as output:
        pq.write_table(pa.table({"text": selected}), output, row_group_size=1024)
    with receipt.open("x", encoding="utf8", newline="\n") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("holdout", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    select_holdout(args.fixture, args.holdout, args.receipt)


if __name__ == "__main__":
    main()
