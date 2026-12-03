"""Replay the independent teacher-context cohort through native Inspect scores."""

import argparse
from pathlib import Path
import sys

from teacher_context_replication import DECODER, MODELS, SEEDS, inspect_protocol, pack_paths, read


def replay(args):
    from tokenizers import Tokenizer

    from replay import publish_verified_cases, replay_completion
    from study import file_digest, summarize
    from teacher_context_report import verify

    protocol, cohort = inspect_protocol(args.freeze)
    tokenizer_digest = read(DECODER / "replay-receipt.json")["tokenizer_sha256"]
    if file_digest(args.tokenizer) != tokenizer_digest:
        raise ValueError("Tokenizer differs from the published decoder")
    settings = protocol["settings"]
    cap = settings["max_new_tokens"]
    summary = {"protocol_sha256": file_digest(args.freeze / "protocol.json"),
               "holdout_sha256": protocol["cohort_sha256"], "frozen": settings}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cases = {}
    for seed in SEEDS:
        for arm in MODELS:
            pack = read(pack_paths()[arm] / "data-receipt.json")
            model_id = f"{seed}/{arm}"
            directory = args.runs / f"seed-{seed}" / arm
            verify(pack, protocol["pack_sha256"][arm], cohort, directory, seed, arm)
            raw = read(directory / "evaluation.json")
            adapter = protocol["checkpoint_sha256"][model_id]
            if raw["adapter_sha256"] != adapter or raw["stats"][str(cap)] != summarize(raw["rows"], cap):
                raise ValueError("Stored replication outcomes differ from their model or verdict receipt")
            for source, row in zip(cohort, raw["rows"], strict=True):
                case_id = f"{model_id}/{source['source_row']}"
                cases[case_id] = {
                    "id": case_id, "model_id": model_id, "adapter_sha256": adapter,
                    "source_row": source["source_row"], "question": source["question"], "target": source["answer"],
                    **replay_completion(row, cap, tokenizer),
                }
    publish_verified_cases(args, summary, cases, purpose="teacher-context-replication-v1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "runs", "tokenizer", "curation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(DECODER))
    sys.path.insert(0, str(args.curation.resolve()))
    replay(args)
