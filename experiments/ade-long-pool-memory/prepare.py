"""Create a fixed-size ADE input from a checksummed OpenThoughts shard."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import pyarrow.parquet as pq

SHARD_SHA256 = "11c37cde12bed21dff55e71ebeea3fa1616cf86432575926992129087bf75848"
REVISION = "bd093c3994fd54d2390985b66988ddf282a55eb6"
SHARD = "data/train-00000-of-00006.parquet"


def make_inputs(shard, ade, output, rows):
    with shard.open("rb") as source:
        found = hashlib.file_digest(source, "sha256").hexdigest()
    if found != SHARD_SHA256:
        raise ValueError(f"unexpected OpenThoughts shard SHA-256: {found}")

    converter_path = ade / "dataset/openthoughts/create_openthoughts_mixed_sharegpt.py"
    normalize = runpy.run_path(str(converter_path))["_normalize_conversations"]
    parquet = pq.ParquetFile(shard)
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    selected = []
    ordinal = 0
    prompt = None
    size = 0
    with (output / "pool.jsonl").open("wb") as sink:
        for batch in parquet.iter_batches(batch_size=128, columns=["system", "conversations"]):
            for source in batch.to_pylist():
                conversations = normalize(source["conversations"])
                contract = [message["from"] for message in conversations] == ["user", "assistant"]
                if contract:
                    text = conversations[1]["value"]
                    contract = (text.startswith("<think>") and text.count("<think>") == 1
                                and text.count("</think>") == 1 and text.split("</think>", 1)[1].strip())
                if contract:
                    if prompt is None:
                        prompt = source["system"]
                    assert isinstance(prompt, str) and prompt and source["system"] == prompt
                    data = (json.dumps({"conversations": conversations}, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                    selected.append(ordinal)
                    sink.write(data)
                    digest.update(data)
                    size += len(data)
                ordinal += 1
                if len(selected) == rows:
                    break
            if len(selected) == rows:
                break
    if len(selected) != rows:
        raise ValueError(f"the fixed shard contains only {len(selected)} matching rows")
    receipt = {"source_revision": REVISION, "source_shard": SHARD, "source_shard_sha256": found,
               "source_shard_row_count": parquet.metadata.num_rows, "source_ordered_ordinals": selected,
               "pool_sha256": digest.hexdigest(), "pool_bytes": size, "pool_rows": rows,
               "system_prompt": prompt}
    (output / "input.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in ("pool_sha256", "pool_rows", "pool_bytes")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("shard", "ade", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--rows", type=int, default=3840)
    args = parser.parse_args()
    make_inputs(args.shard, args.ade, args.output, args.rows)
