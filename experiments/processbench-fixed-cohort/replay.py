"""Freeze, run, and audit a paired ProcessBench subset against the official protocol."""

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
import time
import unicodedata
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


CODE_SHA = "e8024636bcabdf8bd514440551b531d3f90dd18b"
DATA_SHA = "3bdcd5371ed567559a78f559c01c13a6deee7604"
TOKENIZER_SHA = "a09a35458c702b33eeacc393d103063234e8bc28"
GGUF_SHA = "bb5d59e06d9551d752d08b292a50eb208b07ab1f"
GGUF_FILES = {
    "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf": "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
    "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf": "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
}
SPLITS = ("gsm8k", "math", "olympiadbench", "omnimath")
PROMPT_TOKEN_LIMIT = 4000
MAX_TOKENS = 8192
COHORT_SEED = "processbench-paired-20261205-v1"
MODEL = "qwen2.5-7b-instruct-q4-k-m"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def official_protocol(root):
    sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if CODE_SHA != sha:
        raise ValueError(f"Expected the frozen official evaluator, got {sha}")
    source = root / "code/run_eval.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    names = {"prepare_input_boxed", "apply_chat_template", "extract_answer"}
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"re": re}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)
    metric_names = {"error_data", "correct_data", "acc1", "acc2", "f1"}
    metric_statements = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                         and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                         and node.targets[0].id in metric_names]
    if len(metric_statements) != len(metric_names):
        raise ValueError("The pinned official metric statements could not be located uniquely")
    namespace["metric_statements"] = compile(ast.Module(body=sorted(metric_statements, key=lambda node: node.lineno),
                                                        type_ignores=[]), str(source), "exec")
    template = root / "code/templates/critique_template.txt"
    return namespace, template.read_text(encoding="utf-8").strip(), digest(template.read_bytes().replace(b"\r\n", b"\n"))


def original_rows(data):
    return {split: json.loads((data / f"{split}.json").read_bytes()) for split in SPLITS}


def normalized(question):
    return " ".join(re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFKC", question).casefold()))


def trigrams(key):
    words = key.split()
    return set(zip(words, words[1:], words[2:]))


def overlaps(key, known, known_grams):
    if key in known:
        return True
    terms = trigrams(key)
    return len(terms) >= 4 and any(
        len(grams) * 0.82 <= len(terms) <= len(grams) / 0.82
        and len(grams & terms) / len(grams | terms) >= 0.82
        for grams in known_grams
    )


def training_inventory(sources):
    keys, receipts = set(), []
    for path in sources:
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                user = record.get("question")
                if user is None:
                    user = next((message["value"] for message in record.get("conversations", [])
                                 if message["from"] in {"human", "user"}), None)
                if not isinstance(user, str) or not user.strip():
                    raise ValueError(f"No user turn at row {count} in {path}")
                keys.add(normalized(user))
                count += 1
        receipts.append({"dataset": path.parent.name, "rows": count, "sha256": file_digest(path)})
    return keys, receipts


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def freeze(args):
    api, template, template_sha = official_protocol(args.official)
    tokenizer = load_tokenizer(args.tokenizer)
    sources, source_receipts = training_inventory(args.training_source)
    source_grams = [trigrams(key) for key in sources]
    locked, used_keys, used_grams = [], set(), []
    screening = {}
    for split, rows in original_rows(args.data).items():
        groups = defaultdict(list)
        for row in rows:
            groups[normalized(row["problem"])].append(row)
        order = sorted(groups, key=lambda key: digest(f"{COHORT_SEED}:{split}:{key}".encode()))
        accepted = 0
        screening[split] = defaultdict(int)
        for key in order:
            pool = groups[key]
            if len({row["label"] == -1 for row in pool}) != 2:
                continue
            if overlaps(key, sources, source_grams):
                screening[split]["training_overlap"] += 1
                continue
            if overlaps(key, used_keys, used_grams):
                screening[split]["cohort_overlap"] += 1
                continue
            pair = []
            for valid in (True, False):
                side = sorted((row for row in pool if (row["label"] == -1) == valid),
                              key=lambda row: digest(f"{COHORT_SEED}:{row['id']}".encode()))
                for row in side:
                    messages = api["prepare_input_boxed"](template, row)
                    tokens = api["apply_chat_template"](tokenizer, messages)
                    if len(tokens) <= PROMPT_TOKEN_LIMIT:
                        pair.append({"id": row["id"], "split": split, "prompt_tokens": len(tokens),
                                     "prompt_token_sha256": digest(canonical(tokens))})
                        break
            if len(pair) != 2:
                screening[split]["prompt_limit"] += 1
                continue
            partition = "development" if accepted < 6 else "heldout"
            for row in pair:
                locked.append({**row, "question_sha256": digest(key.encode()), "partition": partition})
            used_keys.add(key)
            used_grams.append(trigrams(key))
            accepted += 1
            if accepted == 10:
                break
        if accepted != 10:
            raise ValueError(f"Only {accepted} eligible pairs for {split}")
    write_json(args.manifest, {
        "official_code": CODE_SHA, "dataset_revision": DATA_SHA, "tokenizer_revision": TOKENIZER_SHA,
        "gguf_revision": GGUF_SHA, "gguf_sha256": GGUF_FILES, "template_sha256": template_sha,
        "dataset_sha256": {split: file_digest(args.data / f"{split}.json") for split in SPLITS},
        "tokenizer_sha256": {name: file_digest(args.tokenizer / name) for name in ("tokenizer.json", "tokenizer_config.json")},
        "cohort_seed": COHORT_SEED, "training_sources": source_receipts,
        "training_unique_questions": len(sources), "screening_before_quota": screening, "rows": locked,
    })


def post(url, route, body):
    request = Request(f"{url.rstrip('/')}/{route}", data=canonical(body), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1200) as response:
        return json.load(response)


def contextual_rows(args):
    manifest = json.loads(args.manifest.read_bytes())
    raw = original_rows(args.data)
    for split in SPLITS:
        if manifest["dataset_sha256"][split] != file_digest(args.data / f"{split}.json"):
            raise ValueError(f"Dataset changed for {split}")
    by_id = {row["id"]: row for rows in raw.values() for row in rows}
    partitions = defaultdict(set)
    for row in manifest["rows"]:
        actual = digest(normalized(by_id[row["id"]]["problem"]).encode())
        if actual != row["question_sha256"]:
            raise ValueError(f"Question changed for {row['id']}")
        partitions[actual].add(row["partition"])
    if any(len(parts) != 1 for parts in partitions.values()):
        raise ValueError("A question was assigned to multiple partitions")
    return manifest, by_id


def audit(args):
    manifest, by_id = contextual_rows(args)
    sources, receipts = training_inventory(args.training_source)
    grams = [trigrams(key) for key in sources]
    questions, matched = set(), []
    for row in manifest["rows"]:
        key = normalized(by_id[row["id"]]["problem"])
        if key in questions:
            continue
        questions.add(key)
        if overlaps(key, sources, grams):
            matched.append({"question_sha256": row["question_sha256"], "split": row["split"],
                            "partition": row["partition"], "exact": key in sources})
    write_json(args.scores, {"evaluated_question_groups": len(questions), "training_unique_questions": len(sources),
                             "training_sources": receipts, "overlaps": matched})


def run(args):
    api, template, template_sha = official_protocol(args.official)
    manifest, by_id = contextual_rows(args)
    if manifest["template_sha256"] != template_sha:
        raise ValueError("Prompt template changed")
    tokenizer = load_tokenizer(args.tokenizer)
    for name, expected in manifest["tokenizer_sha256"].items():
        if file_digest(args.tokenizer / name) != expected:
            raise ValueError(f"Tokenizer differed in {name}")
    args.responses.mkdir(parents=True, exist_ok=True)

    def request(row):
        target = args.responses / f"{row['id']}.json"
        if target.exists():
            saved = json.loads(target.read_bytes())
            if saved["identity"] != row or saved["model"] != MODEL:
                raise ValueError(f"Incompatible prior response {target}")
            return row["id"], "reused"
        messages = api["prepare_input_boxed"](template, by_id[row["id"]])
        tokens = api["apply_chat_template"](tokenizer, messages)
        if len(tokens) != row["prompt_tokens"] or digest(canonical(tokens)) != row["prompt_token_sha256"]:
            raise ValueError(f"Prompt differs for {row['id']}")
        started = time.perf_counter()
        reply = post(args.server, "completion", {"prompt": tokens, "temperature": 0, "seed": 42,
                                                  "n_predict": MAX_TOKENS, "cache_prompt": False,
                                                  "repeat_penalty": 1.0, "stream": False})
        if reply.get("truncated") or not isinstance(reply.get("content"), str):
            raise ValueError(f"No full response for {row['id']}")
        result = {"identity": row, "model": MODEL, "reply": reply, "wall_seconds": time.perf_counter() - started}
        temp = target.with_suffix(".tmp")
        write_json(temp, result)
        temp.replace(target)
        return row["id"], reply.get("tokens_predicted")

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        futures = {workers.submit(request, row): row["id"] for row in manifest["rows"]}
        for task in as_completed(futures):
            case_id = futures[task]
            try:
                print(*task.result(), flush=True)
            except Exception as exc:
                failures.append(case_id)
                print(case_id, type(exc).__name__, str(exc), flush=True)
    if failures:
        raise RuntimeError(f"Responses pending for {', '.join(sorted(failures))}")


def pack(args):
    manifest, _ = contextual_rows(args)
    if args.archive.exists():
        raise FileExistsError(args.archive)
    with NamedTemporaryFile(dir=args.archive.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as output:
            for row in manifest["rows"]:
                name = f"{row['id']}.json"
                raw = (args.responses / name).read_bytes()
                saved = json.loads(raw)
                if saved["identity"] != row or saved["model"] != MODEL:
                    raise ValueError(f"Incompatible response for {row['id']}")
                reply = saved["reply"]
                settings = reply["generation_settings"]
                if (reply["model"] != MODEL or reply["truncated"] or reply["tokens_evaluated"] != row["prompt_tokens"]
                        or settings["seed"] != 42 or settings["temperature"] != 0 or settings["n_predict"] != MAX_TOKENS):
                    raise ValueError(f"Model or generation settings changed for {row['id']}")
                output.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
        temp.replace(args.archive)
    finally:
        temp.unlink(missing_ok=True)


def local_parse(text):
    boxes = list(re.finditer(r"\\boxed\{([^}]*)\}", text))
    if not boxes:
        return None, "missing_box"
    try:
        return int(boxes[-1][1].strip()), None
    except ValueError:
        return None, "non_integer_box"


def score_group(records):
    positives = [row for row in records if row["label"] == -1]
    errors = [row for row in records if row["label"] != -1]
    correct_acc = sum(row["match"] for row in positives) / len(positives)
    error_acc = sum(row["match"] for row in errors) / len(errors)
    return {"rows": len(records), "correct_rows": len(positives), "error_rows": len(errors),
            "correct_acc": correct_acc, "earliest_error_acc": error_acc,
            "f1": 2 * error_acc * correct_acc / (error_acc + correct_acc) if error_acc + correct_acc else 0.0,
            "unparseable": sum(row["prediction"] is None for row in records),
            "out_of_range": sum(row["error_kind"] == "out_of_range" for row in records),
            "error_with_correct_final_answer": sum(row["answer_correct"] for row in errors),
            "located_error_with_correct_final_answer": sum(row["answer_correct"] and row["match"] for row in errors)}


def verified_group(records, api):
    import numpy as np

    result = score_group(records)
    official = {"np": np, "res_data": records}
    exec(api["metric_statements"], official)
    for local, upstream in (("earliest_error_acc", "acc1"), ("correct_acc", "acc2"), ("f1", "f1")):
        expected = float(official[upstream]) / 100
        if upstream == "f1" and math.isnan(expected) and result["f1"] == 0.0:
            # The upstream expression yields NaN when both class accuracies are zero.
            continue
        if not math.isclose(result[local], expected, abs_tol=1e-12):
            raise ValueError(f"Official {upstream} did not match the local metric")
    return result


def paired_results(records):
    questions = defaultdict(list)
    for row in records:
        questions[row["question_sha256"]].append(row)
    if any(len(pair) != 2 or sum(row["label"] == -1 for row in pair) != 1 for pair in questions.values()):
        raise ValueError("The frozen cohort no longer has one correct and one erroneous solution per question")
    return {"questions": len(questions),
            "both_localized_correctly": sum(all(row["match"] for row in pair) for pair in questions.values()),
            "same_parseable_prediction": sum(left["prediction"] is not None and left["prediction"] == right["prediction"]
                                             for left, right in questions.values())}


def score(args):
    api, _, _ = official_protocol(args.official)
    manifest, by_id = contextual_rows(args)
    archive = ZipFile(args.responses) if args.responses.is_file() else None
    try:
        records = evaluate(manifest, by_id, api, args.responses, archive)
    finally:
        if archive is not None:
            archive.close()
    metrics = {part: verified_group([row for row in records if row["partition"] == part], api)
               for part in ("development", "heldout")}
    metrics["overall"] = verified_group(records, api)
    metrics["by_split"] = {split: verified_group([row for row in records if row["split"] == split], api) for split in SPLITS}
    metrics["pairs"] = {part: paired_results([row for row in records if row["partition"] == part])
                        for part in ("development", "heldout")}
    write_json(args.scores, {"official_extraction_matches": len(records), "metrics": metrics, "records": records})


def evaluate(manifest, by_id, api, directory, archive=None):
    records = []
    for row in manifest["rows"]:
        expected = by_id[row["id"]]
        name = f"{row['id']}.json"
        saved = json.loads(archive.read(name) if archive is not None else (directory / name).read_bytes())
        if saved["identity"] != row or saved["model"] != MODEL:
            raise ValueError(f"Incompatible response for {row['id']}")
        reply = saved["reply"]
        text = reply["content"]
        prediction, error_kind = local_parse(text)
        try:
            official = int(api["extract_answer"](text))
        except (ValueError, TypeError):
            official = None
        if official != prediction:
            raise ValueError(f"Official extraction differs for {row['id']}")
        label = expected["label"]
        if prediction is not None and not -1 <= prediction < len(expected["steps"]):
            error_kind = "out_of_range"
        elif prediction is not None and prediction != label:
            if prediction == -1:
                error_kind = "missed_error"
            elif label == -1:
                error_kind = "invented_error"
            else:
                error_kind = "wrong_step"
        records.append({**row, "prediction": prediction, "label": label, "match": prediction == label,
                        "error_kind": error_kind, "answer_correct": expected["final_answer_correct"],
                        "stop_type": reply.get("stop_type"), "response_sha256": digest(text.encode()),
                        "generated_tokens": reply.get("tokens_predicted")})
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run", "score", "pack", "audit"))
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--training-source", action="append", type=Path, default=[])
    parser.add_argument("--responses", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:19087")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    {"freeze": freeze, "run": run, "score": score, "pack": pack, "audit": audit}[args.action](args)
