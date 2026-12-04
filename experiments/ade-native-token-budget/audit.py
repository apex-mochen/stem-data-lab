"""Measure the fixed-pool token counts against the SFT backend."""

import argparse
import ast
import json
import sys
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from ade.tasks.contracts import BaselineArtifactRequest
from ade.tasks.data_selection.baseline import build_baseline
from ade.tasks.data_selection.fixed_pool import THINKING_TOKENS, build_fixed_pool
from ade.tasks.data_selection.loader_contract import selected_dataset_entry
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.data.converter import SharegptDatasetConverter
from llamafactory.data.parser import DatasetAttr
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.hparams import DataArguments
from transformers import AutoTokenizer


def baselines(source, stats):
    config = {
        "select_size": 384,
        "data": {
            "fixed_training_data": str(source),
            "fixed_training_data_sha256": stats["fixed_training_data_sha256"],
            "pool_size": stats["source_rows"],
        },
    }
    selected = {}
    for seed in (13, 27, 41):
        artifact = build_baseline(BaselineArtifactRequest(config, seed))
        returned = ast.parse(artifact.content).body[0].body[-1]
        ids = ast.literal_eval(returned.value)
        assert len(ids) == len(set(ids)) == 384
        selected[seed] = ids
    return selected


def audit(source, tokenizer_path, system_prompt, *, row_output=None):
    start = perf_counter()
    inventory, packed, stats = build_fixed_pool(
        str(source), str(tokenizer_path), system_prompt
    )
    compile_seconds = perf_counter() - start
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": list(THINKING_TOKENS)})
    args = DataArguments(
        template="qwen",
        cutoff_len=16384,
        default_system=system_prompt,
        train_on_prompt=False,
        mask_history=False,
        packing=False,
    )
    template = get_template_and_fix_tokenizer(tokenizer, args)
    descriptor = DatasetAttr("file", "fixed-pool")
    descriptor.join(selected_dataset_entry("pack.json"))
    converter = SharegptDatasetConverter(descriptor, args)
    processor = SupervisedDatasetProcessor(template, tokenizer, None, args)
    close = tokenizer.convert_tokens_to_ids("</think>")
    eos = tokenizer.eos_token_id
    selected = {seed: set(ids) for seed, ids in baselines(source, stats).items()}
    selected_counts = {seed: Counter() for seed in selected}
    native = sha256()
    counts, changes = Counter(), Counter()
    examples = []
    start = perf_counter()
    for inv_line, pack_line in zip(BytesIO(inventory), BytesIO(packed), strict=True):
        candidate, row = json.loads(inv_line), json.loads(pack_line)
        assert candidate["candidate_id"] == row["trajectory_id"]
        aligned = converter(row)
        preprocessed = processor.preprocess_dataset(
            {key: [value] for key, value in aligned.items()}
        )
        (ids,), (labels,) = preprocessed["input_ids"], preprocessed["labels"]
        assert len(ids) == len(labels)
        supervised = [label for label in labels if label != -100]
        closing_present = close in supervised
        ends_with_eos = bool(supervised) and eos in supervised[-2:]
        counts["rows"] += 1
        counts["advertised_input_tokens"] += candidate["token_count"]
        counts["actual_input_tokens"] += len(ids)
        counts["supervised_tokens"] += len(supervised)
        counts["closed_thought"] += closing_present
        counts["ends_with_eos"] += ends_with_eos
        truncated = row["target_contract"]["will_truncate"]
        counts["expected_cutoff"] += truncated
        counts["closed_thought_at_expected_cutoff"] += truncated and closing_present
        counts["ends_with_eos_at_expected_cutoff"] += truncated and ends_with_eos
        for seed, candidate_ids in selected.items():
            if candidate["candidate_id"] in candidate_ids:
                summary = selected_counts[seed]
                summary["rows"] += 1
                summary["input_tokens"] += len(ids)
                summary["supervised_tokens"] += len(supervised)
                summary["expected_cutoff"] += truncated
                summary["without_closed_thought"] += not closing_present
                summary["without_terminal_eos"] += not ends_with_eos
        changes[len(ids) - candidate["token_count"]] += 1
        if len(examples) < 8 and (len(ids) != candidate["token_count"] or truncated):
            examples.append(
                {
                    "candidate_id": candidate["candidate_id"],
                    "advertised": candidate["token_count"],
                    "actual": len(ids),
                    "supervised": len(supervised),
                    "expected_cutoff": truncated,
                    "closed_thought": closing_present,
                    "ends_with_eos": ends_with_eos,
                }
            )
        native_row = json.dumps(
            [candidate["candidate_id"], ids, labels], separators=(",", ":")
        ).encode()
        native.update(native_row + b"\n")
        if row_output is not None:
            row_output.write(json.dumps({
                "candidate_id": candidate["candidate_id"],
                "input_tokens": len(ids),
                "supervised_tokens": len(supervised),
                "expected_cutoff": truncated,
                "closed_thought": closing_present,
                "terminal_eos": ends_with_eos,
                "native_row_sha256": sha256(native_row).hexdigest(),
            }, separators=(",", ":")) + "\n")
    with (tokenizer_path / "tokenizer.json").open("rb") as stream:
        tokenizer_file_digest = file_digest(stream, "sha256").hexdigest()
    assert counts["rows"] == stats["training_rows"]
    assert all(summary["rows"] == 384 for summary in selected_counts.values())
    return {
        "counts": dict(counts),
        "input_length_delta_histogram": dict(sorted(changes.items())),
        "examples": examples,
        "pool": stats,
        "tokenizer_file_sha256": tokenizer_file_digest,
        "ordered_native_token_sha256": native.hexdigest(),
        "random_baselines": {
            seed: dict(summary) for seed, summary in selected_counts.items()
        },
        "seconds": {
            "compile": compile_seconds,
            "native_preprocessing": perf_counter() - start,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("meta", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows-output", type=Path, help="Write one tokenization receipt per candidate.")
    args = parser.parse_args()
    system_prompt = json.loads(args.meta.read_text(encoding="utf8"))["system_prompt"]
    with ExitStack() as stack:
        stack.enter_context(redirect_stdout(sys.stderr))
        rows = stack.enter_context(args.rows_output.open("x", encoding="utf8", newline="\n")) if args.rows_output else None
        result = audit(args.source, args.tokenizer, system_prompt, row_output=rows)
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        output.write(json.dumps(result, indent=2) + "\n")
