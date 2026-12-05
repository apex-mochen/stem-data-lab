"""Check the exact-head Windows task matrix and summarize matched pairs."""

import argparse
import json
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = []
    fixtures = None
    digest = None
    for pair in (1, 2, 3):
        for variant in ("base", "head"):
            receipt = json.loads((args.input / f"{pair}-{variant}" / "receipt.json").read_bytes())
            if fixtures is None:
                fixtures = receipt["fixtures"]
                digest = receipt["output_sha256"]
            assert receipt["fixtures"] == fixtures and receipt["output_sha256"] == digest
            assert len(receipt["results"]) == 2
            for row in receipt["results"]:
                assert row["rows"] == 16384 and row["fetch"]["refs"] == 177
                runs.append({"pair": pair, **row})
    summaries = {}
    for delay in (0, 20):
        pairs = []
        filtered = [row for row in runs if row["delay_ms"] == delay]
        for pair in (1, 2, 3):
            base, head = (row for row in filtered if row["pair"] == pair)
            assert (base["variant"], head["variant"]) == ("base", "head")
            pairs.append(100 * (head["seconds"] / base["seconds"] - 1))
        summaries[delay] = {"paired_wall_change_pct": pairs}
        for variant in ("base", "head"):
            rows = [row for row in filtered if row["variant"] == variant]
            summaries[delay][variant] = {
                key: median(row[key] for row in rows)
                for key in ("seconds", "first_batch_seconds", "rows_per_second")
            }
    record = {
        "ray_base": receipt["ray_base"], "pr_head": receipt["pr_head"],
        "python": receipt["python"], "pyarrow": receipt["pyarrow"],
        "fixtures": fixtures, "output_sha256": digest, "summaries": summaries, "runs": runs,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
