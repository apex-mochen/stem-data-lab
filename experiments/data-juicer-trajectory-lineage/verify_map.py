"""Joint check of Ray-independent Data-Juicer PRs #1334 and #1338 on STEM traces."""

import argparse
import hashlib
import json
from pathlib import Path

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper.agent_dialog_normalize_mapper import (
    AgentDialogNormalizeMapper,
)
from data_juicer.utils.constant import Fields, MetaKeys


def main(source, report):
    data = source.read_bytes().replace(b"\r\n", b"\n")
    trajectories = [json.loads(line) for line in data.splitlines()]
    if len(trajectories) != 20:
        raise ValueError("expected the 20 frozen trajectories")
    records, expected = [], []
    for partition in range(4):
        records.append({"id": f"empty-{partition}", "messages": []})
        expected.append([])
        for case in trajectories[5 * partition : 5 * (partition + 1)]:
            messages = [{"role": "user", "content": case["question"]}]
            for step in case["steps"]:
                messages.append({"role": "assistant", "content": step["raw"]})
                if step.get("observed") is not None:
                    messages.append({"role": "tool", "content": step["observed"]})
            records.append({"id": case["id"], "messages": messages})
            expected.append([list(range(len(messages)))])

    first = None
    for workers in (1, 4):
        output = AgentDialogNormalizeMapper(
            emit_turn_source_indices=True, num_proc=workers
        ).run(NestedDataset.from_list(records))
        actual = [
            json.loads(row[Fields.meta][MetaKeys.agent_turn_source_indices])
            for row in output
        ]
        assert actual == expected
        rows = output.to_list()
        assert [row["id"] for row in rows] == [row["id"] for row in records]
        if first is None:
            first = rows
        else:
            assert first == rows
    result = {
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "pull_requests": [1334, 1338],
        "rows": len(records),
        "empty_rows": 4,
        "workers": [1, 4],
        "exact_output_and_source_indices": True,
    }
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    main(args.source, args.report)
