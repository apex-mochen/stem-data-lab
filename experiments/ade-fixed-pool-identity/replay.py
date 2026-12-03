"""Offline reproduction of fixed-pool identity after a same-size source reorder."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

ROLLOUT_DIGEST = "b04f1903be5fa6384c9019596db90e3943774b6fa0e12eda0b379e657aeb6141"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode_rows(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows
    ).encode()


def build_tokenizer(path, rows):
    tokens = {"[UNK]": 0, "[PAD]": 1}
    for row in rows:
        for message in row["conversations"]:
            for word in message["value"].split():
                tokens.setdefault(word, len(tokens))
    backend = Tokenizer(WordLevel(tokens, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        chat_template=(
            "{% for message in messages %}"
            "{{ message['role'] + '\\n' + message['content'] + '\\n' }}"
            "{% endfor %}"
        ),
    )
    tokenizer.save_pretrained(path)


def first_question(payload):
    return json.loads(payload.splitlines()[0])["conversations"][0]["value"]


def check_engine_binding(module, config, inventory, training, stats):
    sys.path.insert(0, str(module.parents[3]))
    from ade.tasks.contracts import EngineArtifactBindingRequest
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact

    row = json.loads(training.splitlines()[0])
    request = EngineArtifactBindingRequest(
        binding_uri="run://replay/selection",
        compiled_kind="data_selection",
        compiled_content=b"",
        task_config={
            **config,
            "select_size": 1,
            "data": {**config["data"], "dataset_name": "replay"},
        },
        engine_config={"sft": {}},
    )
    materialized = bind_engine_artifact(request)
    assert materialized.objects[1].content == inventory
    assert materialized.objects[2].content == training
    realization = {
        "schema_version": "ade.data_selection_realization.v1",
        "selection": {"selection_size": 1, "selected_ids": [row["trajectory_id"]]},
        "selected_rows": [row],
        "candidate_pool": {"stats": stats},
    }
    binding = bind_engine_artifact(replace(request, final_realization=realization))
    dataset = binding.input_payload["sft"]["dataset"]
    assert dataset["candidate_pool_identity"]["stats"] == stats
    selected = next(item for item in binding.objects if item.uri == dataset["data_ref"])
    assert json.loads(selected.content) == [row]
    bad_stats = {**stats, "fixed_training_data_sha256": "0" * 64}
    bad_realization = {**realization, "candidate_pool": {"stats": bad_stats}}
    try:
        bind_engine_artifact(replace(request, final_realization=bad_realization))
    except ValueError as error:
        assert "fixed_training_data_sha256 mismatch" in str(error)
    else:
        raise AssertionError("Engine accepted a selection from another source version")
    return "matching pin accepted; mismatched final receipt rejected"


def probe(module, raw, work, variant):
    work.mkdir()
    cases = [
        json.loads(line)
        for line in raw.splitlines()
        if line.strip()
    ]
    selected = [case for case in cases if isinstance(case["final"], str) and case["final"].strip()]
    rows = [
        {
            "conversations": [
                {"from": "user", "value": case["question"]},
                {
                    "from": "assistant",
                    "value": (
                        "<think>" + "\n".join(step["raw"] for step in case["steps"])
                        + "</think>\n" + case["final"]
                    ),
                },
            ],
        }
        for case in selected
    ]
    assert len(rows) > 1 and rows[0] != rows[-1]

    tokenizer_path = work / "tokenizer"
    build_tokenizer(tokenizer_path, rows)
    original = encode_rows(rows)
    reordered = encode_rows(list(reversed(rows)))
    assert len(original) == len(reordered) and sha(original) != sha(reordered)
    source = work / "trajectories.jsonl"
    source.write_bytes(original)
    config = {
        "data": {"fixed_training_data": str(source), "pool_size": len(rows)},
        "base_model": str(tokenizer_path),
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": "Solve the problem."}},
    }
    loader = runpy.run_path(str(module))["build_fixed_pool_from_task"]
    inv_a, input_a, stats_a = loader(config)
    pinned = {
        **config,
        "data": {**config["data"], "fixed_training_data_sha256": sha(original)},
    }
    initial_pinned_ok = loader(pinned)[1] == input_a
    replacement = work / "source-next.jsonl"
    replacement.write_bytes(reordered)
    replacement.replace(source)
    inv_b, input_b, stats_b = loader(config)
    failure = None
    try:
        loader(pinned)
    except ValueError as error:
        failure = str(error)
    # A separate copy of the public module has a cold memoization cache.
    cold = runpy.run_path(str(module))["build_fixed_pool_from_task"]
    inv_c, input_c, stats_c = cold(config)
    assert first_question(input_a) == rows[0]["conversations"][0]["value"]
    assert first_question(input_c) == rows[-1]["conversations"][0]["value"]
    matches_cold = (inv_b, input_b, stats_b) == (inv_c, input_c, stats_c)
    assert initial_pinned_ok
    assert matches_cold == (variant == "patched")
    mid_read_rejected = None
    engine_check = None
    if variant == "patched":
        assert failure and "fixed_training_data_sha256 mismatch" in failure
        assert stats_a["fixed_training_data_sha256"] == sha(original)
        assert stats_b["fixed_training_data_sha256"] == sha(reordered)
        current_pin = {"data": {**config["data"], "fixed_training_data_sha256": sha(reordered)}}
        engine_check = check_engine_binding(
            module, {**config, **current_pin}, inv_b, input_b, stats_b
        )

        read_bytes = Path.read_bytes
        uncached = runpy.run_path(str(module))["build_fixed_pool_from_task"]

        def replace_before_read(path):
            if path == source:
                replacement.write_bytes(original)
                replacement.replace(source)
            return read_bytes(path)

        with patch.object(Path, "read_bytes", replace_before_read):
            try:
                uncached(config)
            except ValueError as error:
                assert "changed while it was being read" in str(error)
                mid_read_rejected = True
            else:
                raise AssertionError("Pool accepted bytes from a different snapshot")
    else:
        assert failure is None
    return {
        "variant": variant,
        "module_sha256": sha(module.read_bytes().replace(b"\r\n", b"\n")),
        "source_rollout_sha256": sha(raw),
        "recorded_rollouts": len(cases),
        "candidate_rows_with_recorded_finals": len(rows),
        "source_bytes_each": len(original),
        "version_a_source_sha256": sha(original),
        "version_b_source_sha256": sha(reordered),
        "version_a_inventory_sha256": sha(inv_a),
        "version_a_training_sha256": sha(input_a),
        "version_a_token_stats": {
            key: stats_a[key]
            for key in ("source_rows", "training_rows", "truncated_rows", "cutoff_len")
        },
        "version_b_warm_training_sha256": sha(input_b),
        "version_b_cold_training_sha256": sha(input_c),
        "warm_source_matches_cold": matches_cold,
        "replacement_between_hash_and_read_rejected": mid_read_rejected,
        "engine_binding": engine_check,
        "declared_original_pin_accepted": initial_pinned_ok,
        "declared_original_pin_rejected_after_reorder": failure,
        "actual_source_sha256": [stats_a.get("fixed_training_data_sha256"), stats_b.get("fixed_training_data_sha256")],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--variant", choices=("baseline", "patched"), required=True)
    args = parser.parse_args()
    args.module = args.module.resolve()
    raw = args.rollouts.read_bytes().replace(b"\r\n", b"\n")
    if sha(raw) != ROLLOUT_DIGEST:
        raise ValueError("rollout checksum mismatch")
    result = probe(args.module, raw, args.work, args.variant)
    out = json.dumps(result, indent=2) + "\n"
    (args.work / "receipt.json").write_text(out, encoding="utf8", newline="\n")
    print(out, end="")


if __name__ == "__main__":
    main()
