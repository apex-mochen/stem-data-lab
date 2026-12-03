"""Choose a math decoding protocol on development data, then lock the holdout."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ade-matched-llamafactory"), str(ROOT / "ade-semantic-repair-training")]
from math_scoring import NUMBER, auxiliary_answer, parsed_answer
from prepare import as_json, digest, gold, read_jsonl

DEV_SIZE = 24
HOLDOUT_RANGE = (1024, 1088)
OLDER_TEST_RANGES = ((0, 128), (384, 512), (640, 768))
CAPS = (64, 128, 256, 384)
ARMS = ("random", "outcome", "trace_quality")
SEEDS = (13, 27, 41)
BATCH = 8

PROMPTS = {
    "step_by_step": "Solve the math problem step by step. End the response with #### followed by the final number.",
    "bounded_reasoning": "Solve the math problem in at most two concise sentences. Put #### followed by the final number on the last line.",
    "answer_only": "Solve the math problem. Respond with the final number only, on a single line.",
}


def normalize(text):
    return " ".join(text.casefold().split())


def write(path, obj):
    with path.open("xb") as handle:
        handle.write(as_json(obj))


def restore(path):
    return json.loads(path.read_bytes())


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def splits(args):
    source = restore(args.collection)
    train = read_jsonl(args.gsm8k / "train.jsonl", source["splits_sha256"]["train"])
    test = read_jsonl(args.gsm8k / "test.jsonl", source["splits_sha256"]["test"])
    rollouts = read_jsonl(args.rollouts, source["rollouts_sha256"])
    fixed = {normalize(row["question"]) for row in rollouts}
    train_questions = {normalize(row["question"]) for row in train}
    test_questions = {normalize(row["question"]) for row in test}
    return train, test, fixed, train_questions, test_questions, source


def dev_rows(train, fixed, test_questions):
    candidates = [(i, row) for i, row in enumerate(train)
                  if normalize(row["question"]) not in fixed | test_questions]
    candidates.sort(key=lambda item: digest(("ade-dev-v1\n" + item[1]["question"]).encode()))
    return canonical_rows(candidates[:DEV_SIZE])


def holdout_rows(test, train_questions):
    by_hash = sorted(enumerate(test), key=lambda item: digest(item[1]["question"].encode()))
    start, end = HOLDOUT_RANGE
    old_questions = {normalize(row["question"]) for a, b in OLDER_TEST_RANGES for _, row in by_hash[a:b]}
    rows = canonical_rows(by_hash[start:end])
    if any(normalize(item["question"]) in train_questions | old_questions for item in rows):
        raise ValueError("New holdout overlaps a training or recorded older evaluation question")
    return rows


def canonical_rows(items):
    rows = [{"source_row": i, "question": row["question"], "answer": gold(row)} for i, row in items]
    if len(rows) != len({normalize(row["question"]) for row in rows}):
        raise ValueError("Duplicate questions in pinned cohort")
    return rows


def strict_terminal_answer(text):
    explicit_value = auxiliary_answer(text)
    if explicit_value is not None:
        return explicit_value
    if "\n" not in text.strip():
        return parsed_answer(text)
    return None


BOXED_NUMBER = re.compile(r"\\boxed\s*\{\s*\$?\s*(" + NUMBER + r")\s*\}")
BOLD_NUMBER = re.compile(r"\*\*\s*\$?\s*(" + NUMBER + r")\s*\*\*")
CONCLUSION = re.compile(r"^(?:so|thus|therefore|hence|in conclusion|in total)\b", re.I)
TAIL_CONFLICT = re.compile(r"\d|[+=<>]|\\(?:times|div|frac)\b|\b(?:instead|or|versus|not)\b", re.I)
CLOSERS = {r"\]", r"\)", "$$", "$"}


def terminal_answer(text):
    strict = strict_terminal_answer(text)
    if strict is not None:
        return strict
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    while lines and lines[-1] in CLOSERS:
        lines.pop()
    if not lines:
        return None
    last = lines[-1]
    boxed = list(BOXED_NUMBER.finditer(last))
    bold = list(BOLD_NUMBER.finditer(last))
    marker = None
    if len(boxed) == 1 and not bold:
        marker = boxed[0]
    elif len(bold) == 1 and not boxed and CONCLUSION.match(last):
        marker = bold[0]
    if marker is None or TAIL_CONFLICT.search(last[marker.end():]):
        return None
    return parsed_answer(marker[1])


def verdict(text, finished, correct_value):
    answer = terminal_answer(text) if finished else None
    state = ("unfinished" if not finished else "missing_final" if answer is None
             else "correct" if answer == correct_value else "wrong_final")
    strict_answer = strict_terminal_answer(text) if finished else None
    return {"state": state, "answer": answer, "strict_answer": strict_answer}


def adapter(args, seed, arm):
    if arm == "base":
        return None, None
    folder = args.runs / f"seed-{seed}" / arm
    receipt = restore(folder / "training-receipt.json")
    path = folder / receipt["adapter_path"]
    if (
        receipt["arm"] != arm or receipt["seed"] != seed
        or receipt["data_receipt_sha256"] != file_digest(args.packs / "data-receipt.json")
        or receipt["adapter_sha256"] != file_digest(path / "adapter_model.safetensors")
    ):
        raise ValueError("Checkpoint identity or training data changed")
    return path, receipt["adapter_sha256"]


class Decoder:
    def __init__(self, args, seed, arm):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        self.torch = torch
        self.device = torch.device(args.device)
        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=dtype)
        self.model.to(self.device).eval()
        path, self.adapter = adapter(args, seed, arm)
        if path is not None:
            self.model = PeftModel.from_pretrained(self.model, path, is_trainable=False).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.tokenizer.padding_side = "left"
        original = self.model.generation_config
        for forbidden in ("forced_eos_token_id", "forced_bos_token_id", "max_time", "stop_strings"):
            if getattr(original, forbidden, None) is not None:
                raise ValueError(f"Cannot replay a shorter cap with {forbidden}")
        self.eos = set(original.eos_token_id if isinstance(original.eos_token_id, list)
                       else [original.eos_token_id])
        self.config = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True,
            repetition_penalty=original.repetition_penalty, eos_token_id=sorted(self.eos),
            pad_token_id=self.tokenizer.pad_token_id,
        )

    def run(self, rows, system, caps):
        raw = []
        started = perf_counter()
        with self.torch.inference_mode():
            for begin in range(0, len(rows), BATCH):
                batch = rows[begin:begin + BATCH]
                prompts = [
                    self.tokenizer.apply_chat_template(
                        [{"role": "system", "content": system}, {"role": "user", "content": row["question"]}],
                        tokenize=True, add_generation_prompt=True,
                    )
                    for row in batch
                ]
                tokens = self.tokenizer.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to(self.device)
                generated = self.model.generate(
                    **tokens, generation_config=self.config, max_new_tokens=max(caps),
                )[:, tokens.input_ids.shape[1]:].tolist()
                for row, values in zip(batch, generated, strict=True):
                    stop = next((i for i, token in enumerate(values) if token in self.eos), None)
                    valid = values[:stop + 1] if stop is not None else values
                    raw.append({
                        "source_row": row["source_row"], "gold": row["answer"],
                        "token_ids": valid, "results": {str(cap): self.score(row, valid, stop, cap) for cap in caps},
                    })
        return {"rows": raw, "seconds": perf_counter() - started, "adapter_sha256": self.adapter,
                "stats": {str(cap): summarize(raw, cap) for cap in caps}}

    def score(self, row, valid, stop, cap):
        finished = stop is not None and stop < cap
        text = self.tokenizer.decode(valid[:cap], skip_special_tokens=True)
        return dict(verdict(text, finished, row["answer"]), tokens=min(len(valid), cap), completion=text)


def summarize(rows, cap):
    verdicts = [row["results"][str(cap)] for row in rows]
    counts = Counter(item["state"] for item in verdicts)
    return {"examples": len(verdicts), "total_tokens": sum(item["tokens"] for item in verdicts),
            **{name: counts[name] for name in ("correct", "wrong_final", "missing_final", "unfinished")}}


def release_decoder(decoder):
    import gc
    import torch
    del decoder.model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def study_id(args, source):
    return {
        "data_release": source["splits_sha256"], "model_sha256": file_digest(args.model / "model.safetensors"),
        "training_pack_sha256": file_digest(args.packs / "data-receipt.json"),
        "scorer_sha256": file_digest(Path(__file__)),
        "math_parser_sha256": file_digest(ROOT / "ade-semantic-repair-training/math_scoring.py"),
        "holdout_rank_range": list(HOLDOUT_RANGE),
        "decoding": {"temperature_sampling": False, "batch": BATCH, "dtype": "bf16" if args.device == "cuda" else "fp32"},
        "eos_required": True, "older_test_rank_ranges": [list(bounds) for bounds in OLDER_TEST_RANGES],
    }


def develop(args, data, identity):
    train, _, fixed, _, test_questions, _ = data
    rows = dev_rows(train, fixed, test_questions)
    write(args.output / "development-cohort.json", rows)
    results = {}
    for arm in ("base", *ARMS):
        decoder = Decoder(args, 13, arm)
        results[arm] = {}
        for key, prompt in PROMPTS.items():
            item = decoder.run(rows, prompt, CAPS)
            results[arm][key] = item
            print("development", arm, key, item["stats"], flush=True)
        release_decoder(decoder)
    freeze(args, identity, results)


def freeze(args, identity, results):
    scoreboard = []
    for name in PROMPTS:
        for cap in CAPS:
            entries = [bucket[name]["stats"][str(cap)] for bucket in results.values()]
            item = {key: sum(entry[key] for entry in entries) for key in entries[0]}
            scoreboard.append(dict(prompt=name, limit=cap, **item))
    ranked = sorted(scoreboard, key=lambda row: (
        -row["correct"], row["unfinished"], row["total_tokens"], row["limit"], row["prompt"],
    ))
    setting = ranked[0]
    write(args.output / "development-results.json", results)
    protocol = {
        "identity": identity, "development_cohort_sha256": file_digest(args.output / "development-cohort.json"),
        "development_results_sha256": file_digest(args.output / "development-results.json"),
        "selection_rule": "Most correct in a 96-item balanced development panel, then fewer truncations, then fewer emitted tokens.",
        "comparison": ranked,
        "frozen": {"prompt_id": setting["prompt"], "system": PROMPTS[setting["prompt"]], "max_new_tokens": setting["limit"]},
    }
    write(args.output / "frozen-protocol.json", protocol)
    print("selected", protocol["frozen"], flush=True)


def rescore_development(args, data, identity):
    previous_path = args.protocol.parent
    prior = restore(args.protocol)
    if file_digest(args.protocol) != args.protocol_sha256:
        raise ValueError("Earlier development protocol digest mismatch")
    for field, expected in prior["identity"].items():
        if field != "scorer_sha256" and identity[field] != expected:
            raise ValueError(f"Development source changed at {field}")
    for name in ("development-cohort", "development-results"):
        artifact = previous_path / f"{name}.json"
        if file_digest(artifact) != prior[name.replace("-", "_") + "_sha256"]:
            raise ValueError("Earlier development result digest changed")
    rows = restore(previous_path / "development-cohort.json")
    if rows != dev_rows(data[0], data[2], data[4]):
        raise ValueError("Development membership changed")
    write(args.output / "development-cohort.json", rows)
    results = restore(previous_path / "development-results.json")
    for arm in results.values():
        for prompt in arm.values():
            for row in prompt["rows"]:
                for item in row["results"].values():
                    finished = item["state"] != "unfinished"
                    reviewed = verdict(item["completion"], finished, row["gold"])
                    if reviewed["strict_answer"] != item["answer"]:
                        raise ValueError("New parser altered a frozen strict reading")
                    item.update(reviewed)
            prompt["stats"] = {str(cap): summarize(prompt["rows"], cap) for cap in CAPS}
    freeze(args, identity, results)


def holdout(args, data, identity):
    if file_digest(args.protocol) != args.protocol_sha256:
        raise ValueError("The frozen protocol bytes differ from the reviewed commitment")
    protocol = restore(args.protocol)
    if protocol["identity"] != identity:
        raise ValueError("Scorer, corpus or training pack drift after protocol freeze")
    _, test, _, train_questions, _, _ = data
    rows = holdout_rows(test, train_questions)
    write(args.output / "holdout-cohort.json", rows)
    caps = (protocol["frozen"]["max_new_tokens"],)
    settings = {"base": (None, "base"), **{f"{seed}/{arm}": (seed, arm) for seed in SEEDS for arm in ARMS}}
    reports = {}
    for label, (seed, arm) in settings.items():
        decoder = Decoder(args, seed, arm)
        reports[label] = decoder.run(rows, protocol["frozen"]["system"], caps)
        release_decoder(decoder)
        print("holdout", label, reports[label]["stats"], flush=True)
        write(args.output / f"{label.replace('/', '-')}.json", reports[label])
    summary = {
        "protocol_sha256": args.protocol_sha256, "holdout_sha256": file_digest(args.output / "holdout-cohort.json"),
        "frozen": protocol["frozen"], "cohort_size": len(rows), "models": {
            label: {k: v for k, v in result.items() if k != "rows"} for label, result in reports.items()
        },
    }
    write(args.output / "holdout-summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("develop", "rescore", "holdout"))
    for name in ("gsm8k", "collection", "rollouts", "model", "packs", "runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.phase in ("rescore", "holdout") and not (args.protocol and args.protocol_sha256):
        parser.error("holdout requires the frozen protocol and its verified SHA-256")
    data = splits(args)
    identity = study_id(args, data[-1])
    if identity["model_sha256"] != restore(args.packs / "data-receipt.json")["model"]["weight_sha256"]:
        parser.error("the base model is not the one pinned in the training pack")
    args.output.mkdir(parents=True, exist_ok=False)
    {"develop": develop, "rescore": rescore_development, "holdout": holdout}[args.phase](args, data, identity)
