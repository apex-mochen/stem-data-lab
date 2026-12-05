"""Compare two index-rendering methods and a prefix judge on the frozen cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from replay import (
    MODEL, canonical, contextual_rows, digest, file_digest, load_tokenizer, local_parse,
    official_protocol, paired_results, post, verified_group,
)


METHODS = ("index_only", "index_grammar", "step_prefix")
MAX_TOKENS = 24
INDEX_SUFFIX = r" Output only the boxed integer index. Do not solve the problem or state its final answer."
STEP_TASK = (
    "Check the final paragraph in the partial solution below. Treat every previous paragraph as already verified. "
    "Mark ERROR if the final paragraph makes a new mathematical or logical mistake. "
    "Mark OK if it is valid as written. Return only OK or ERROR."
)


def text_digest(path):
    return digest(path.read_bytes().replace(b"\r\n", b"\n"))


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def journal_identity(args, methods):
    return {"partition": args.partition, "methods": list(methods), "manifest_sha256": text_digest(args.manifest),
            "ablation_code_sha256": text_digest(Path(__file__)), "model": MODEL}


def grammar(alternatives):
    return "root ::= " + " | ".join(json.dumps(text) for text in alternatives) + "\n"


def query(args, api, tokenizer, messages, restriction):
    tokens = api["apply_chat_template"](tokenizer, messages)
    payload = {"prompt": tokens, "temperature": 0, "seed": 42, "n_predict": MAX_TOKENS,
               "repeat_penalty": 1.0, "cache_prompt": False, "stream": False}
    if restriction is not None:
        payload["grammar"] = restriction
    start = time.perf_counter()
    reply = post(args.server, "completion", payload)
    settings = reply["generation_settings"]
    if (reply["model"] != MODEL or reply["truncated"] or reply["tokens_evaluated"] != len(tokens)
            or settings["seed"] != 42 or settings["temperature"] != 0 or settings["n_predict"] != MAX_TOKENS):
        raise ValueError("Backend did not honor the request configuration")
    return {"text": reply["content"], "prompt_tokens": len(tokens), "output_tokens": reply["tokens_predicted"],
            "token_sha256": digest(canonical(tokens)), "grammar_sha256": digest(restriction.encode()) if restriction else None,
            "stop_type": reply["stop_type"], "seconds": time.perf_counter() - start}


def generate_case(args, method, task, api, template, tokenizer):
    if method != "step_prefix":
        messages = api["prepare_input_boxed"](template, task)
        messages[-1]["content"] += INDEX_SUFFIX
        choices = [f"\\boxed{{{index}}}" for index in [-1, *range(len(task["steps"]))]]
        rule = grammar(choices) if method == "index_grammar" else None
        return [query(args, api, tokenizer, messages, rule)]
    calls = []
    for index, _ in enumerate(task["steps"]):
        steps = "\n\n".join(f"<paragraph_{j}>\n{text}\n</paragraph_{j}>" for j, text in enumerate(task["steps"][:index + 1]))
        content = f"{STEP_TASK}\n\n[Problem]\n{task['problem']}\n\n[Partial solution]\n{steps}"
        result = query(args, api, tokenizer, [{"role": "user", "content": content}], grammar(["OK", "ERROR"]))
        calls.append(result)
        if result["text"] != "OK":
            break
    return calls


def summarize(case, task, method, calls, api):
    if method == "step_prefix":
        if (not calls or len(calls) > len(task["steps"])
                or any(call["text"] != "OK" for call in calls[:-1])):
            raise ValueError(f"Prefix call order differs for {case['id']}")
        last = calls[-1]["text"]
        if last == "ERROR":
            prediction, kind = len(calls) - 1, None
        elif last == "OK" and len(calls) == len(task["steps"]):
            prediction, kind = -1, None
        else:
            prediction, kind = None, "invalid_step_judgment"
    else:
        if len(calls) != 1:
            raise ValueError(f"Expected one index call for {case['id']}")
        text = calls[0]["text"]
        prediction, kind = local_parse(text)
        try:
            official = int(api["extract_answer"](text))
        except (ValueError, TypeError):
            official = None
        if prediction != official:
            raise ValueError(f"Official parsing differs for {case['id']}")
        if prediction is not None and not -1 <= prediction < len(task["steps"]):
            kind = "out_of_range"
    return {**case, "label": task["label"], "prediction": prediction, "error_kind": kind,
            "answer_correct": task["final_answer_correct"], "match": prediction == task["label"],
            "requests": len(calls), "prompt_tokens_total": sum(call["prompt_tokens"] for call in calls),
            "output_tokens_total": sum(call["output_tokens"] for call in calls)}


def freeze_lock(args, dev):
    manifest = json.loads(args.manifest.read_bytes())
    development_ids = [row["id"] for row in manifest["rows"] if row["partition"] == "development"]
    if dev["partition"] != "development" or set(dev["methods"]) != set(METHODS):
        raise ValueError("Selection requires all development methods")
    for method in METHODS:
        if [row["id"] for row in dev["methods"][method]["records"]] != development_ids:
            raise ValueError(f"Development cases do not match the manifest for {method}")
    selected = max(METHODS, key=lambda method: (dev["methods"][method]["metrics"]["f1"],
                                               dev["methods"][method]["metrics"]["earliest_error_acc"]))
    return {"selected": selected, "methods": list(METHODS), "manifest_sha256": text_digest(args.manifest),
            "ablation_code_sha256": text_digest(Path(__file__)), "development_sha256": text_digest(args.development),
            "criterion": "harmonic mean, earliest-error accuracy, then method order",
            "model": MODEL, "maximum_generation_tokens": MAX_TOKENS}


def stage_methods(args):
    if args.partition == "development":
        return METHODS
    dev = json.loads(args.development.read_bytes())
    lock = json.loads(args.lock.read_bytes())
    if dev["partition"] != "development" or lock != freeze_lock(args, dev):
        raise ValueError("The held-out run requires a matching development lock")
    return (lock["selected"],)


def run(args):
    methods = stage_methods(args)
    manifest, by_id = contextual_rows(args)
    api, template, template_sha = official_protocol(args.official)
    if manifest["template_sha256"] != template_sha:
        raise ValueError("Official prompt changed")
    cases = [row for row in manifest["rows"] if row["partition"] == args.partition]
    identity = journal_identity(args, methods)
    if args.raw.exists():
        previous = json.loads(args.raw.read_bytes())
        if previous["identity"] != identity:
            raise ValueError("The response journal belongs to a different run")
        results = previous["results"]
    else:
        results = {method: {} for method in methods}

    if not args.replay_only:
        tokenizer = load_tokenizer(args.tokenizer)
        for name, expected in manifest["tokenizer_sha256"].items():
            if file_digest(args.tokenizer / name) != expected:
                raise ValueError(f"Tokenizer changed in {name}")
        work = [(method, row) for row in cases for method in methods if row["id"] not in results[method]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [(method, row, pool.submit(generate_case, args, method, by_id[row["id"]], api, template, tokenizer))
                    for method, row in work]
            for method, row, job in jobs:
                results[method][row["id"]] = job.result()
                partial = args.raw.with_suffix(".tmp")
                write_json(partial, {"identity": identity, "results": results})
                partial.replace(args.raw)
                print(method, row["id"], len(results[method][row["id"]]), flush=True)

    report = {}
    for method in methods:
        if set(results[method]) != {row["id"] for row in cases}:
            raise ValueError(f"Incomplete results for {method}")
        records = [summarize(row, by_id[row["id"]], method, results[method][row["id"]], api) for row in cases]
        report[method] = {"metrics": verified_group(records, api), "pairs": paired_results(records), "records": records}
    write_json(args.scores, {"partition": args.partition, "methods": report})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("partition", choices=("development", "heldout", "lock"))
    for flag in ("data", "official", "manifest", "tokenizer", "raw", "scores", "development", "lock"):
        cli.add_argument(f"--{flag}", type=Path)
    cli.add_argument("--server", default="http://127.0.0.1:19087")
    cli.add_argument("--replay-only", action="store_true")
    args = cli.parse_args()
    if args.partition == "lock":
        write_json(args.lock, freeze_lock(args, json.loads(args.development.read_bytes())))
    else:
        run(args)
