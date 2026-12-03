"""Verify source replacement and JSONL record fidelity in ADE's streaming build."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def encode_row(prompt, answer):
    row = {"conversations": [{"from": "user", "value": prompt},
                             {"from": "assistant", "value": f"<think>Check.</think>{answer}"}]}
    return json.dumps(row, ensure_ascii=False).encode("utf-8")


def compile_with_source_edit(pool, source, tokenizer, original, replacement):
    batches = pool._tokenizer_batches
    offset = len(original) - len(replacement)

    def edit_after_first_batch(stream, system_prompt):
        records = batches(stream, system_prompt)
        yield next(records)
        with source.open("r+b") as writer:
            writer.seek(offset)
            writer.write(replacement)
        yield from records

    with patch.object(pool, "_tokenizer_batches", edit_after_first_batch):
        try:
            pool.build_fixed_pool(str(source), str(tokenizer), "Solve the problem.")
        except ValueError as error:
            assert str(error) == "Data Selection fixed pool changed while it was being read"
        else:
            raise AssertionError("A source edited during tokenization entered the cache")


def check(checkout, tokenizer):
    sys.path.insert(0, str(checkout.resolve()))
    from ade.tasks.data_selection import fixed_pool

    system_prompt = "Solve the problem."
    prompt = "café\u2028What is two plus two? " * 16
    first = encode_row(prompt, "4")
    last = encode_row("Last record", "4")
    replacement = encode_row("Last record", "8")
    assert len(last) == len(replacement)
    source_bytes = b"\r\n" + (first + b"\r\n" + first + b"\r" + first + b"\n") * 128 + last
    original_sha = hashlib.sha256(source_bytes).hexdigest()
    replacement_sha = hashlib.sha256(source_bytes[:-len(last)] + replacement).hexdigest()

    with TemporaryDirectory() as scratch:
        source = Path(scratch) / "pool.jsonl"
        source.write_bytes(source_bytes)
        compile_with_source_edit(fixed_pool, source, tokenizer, source_bytes, replacement)
        assert fixed_pool._build_fixed_pool_cached.cache_info().currsize == 0
        args = (str(source), str(tokenizer), system_prompt)
        try:
            fixed_pool.build_fixed_pool(*args, expected_sha256=original_sha)
        except ValueError as error:
            assert "fixed_training_data_sha256 mismatch" in str(error)
        else:
            raise AssertionError("The stale digest pin was accepted")
        inventory, training, stats = fixed_pool.build_fixed_pool(*args, expected_sha256=replacement_sha)
        assert fixed_pool.build_fixed_pool(*args, expected_sha256=replacement_sha) == (inventory, training, stats)
        assert stats["fixed_training_data_sha256"] == replacement_sha
        records = [json.loads(line) for line in io.BytesIO(training)]
        assert len(records) == stats["source_rows"] == 385
        assert records[0]["trajectory_id"] == "openthoughts-0001"
        assert records[0]["conversations"][0]["value"] == prompt
        assert records[-1]["trajectory_id"] == "openthoughts-0385"
        assert records[-1]["conversations"][1]["value"].endswith("8")
        return {"source_bytes": len(source_bytes), "original_sha256": original_sha,
                "replacement_sha256": replacement_sha, "verified_rows": len(records),
                "rejected_during_tokenization": True, "rejected_stale_pin": True,
                "valid_warm_replay": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.checkout, args.tokenizer), indent=2))
