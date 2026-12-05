"""Compare Data-Juicer Chinese perplexity across worker configurations."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import kenlm
import sentencepiece


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_fixture(source):
    rows = []
    for item in json.loads(source.read_bytes())["rows"]:
        row = item["row"]
        text = row["text"].strip()[:512]
        if text:
            rows.append({"row_id": f"wikipedia-{row['id']}", "text": text})
    controls = {
        "issue": "支付完成",
        "issue-sentence": "订单已支付完成，请返回订单详情查看收据。",
        "issue-traditional": "支付完成，請返回訂單詳情查看收據。",
        "payment-status": "交易成功，款项已经到账。",
        "ordinary-sentence": "北京是中国的首都，拥有丰富的历史文化。",
        "technical": "模型在测试集上的准确率为 93.5%，随后重新训练。",
        "punctuation": "。？！……",
        "whitespace": "支付完成\n\n查看订单\t下载收据",
        "out-of-domain": "刚刚恭喜🧪ab12_！",
        "english": "The payment has been completed.",
    }
    rows.extend({"row_id": name, "text": text} for name, text in controls.items())
    return rows, controls


def native_score(tokenizer, model, text):
    rendered = " ".join(tokenizer.encode_as_pieces(text))
    lines = rendered.splitlines()
    events = sum(len(line.split()) + 1 for line in lines)
    log_probability = sum(model.score(line) for line in lines)
    perplexity = round(10 ** (-log_probability / events), 1) if events else 0.0
    return {"pieces": tokenizer.encode_as_pieces(text), "scored_events": events,
            "log10_probability": log_probability, "perplexity": perplexity}


def run_cli(args, fixture, method, workers, max_ppl, expected):
    case = args.output / f"{method}-{workers}-{max_ppl:g}"
    case.mkdir()
    output = case / "output.jsonl"
    config = {
        "project_name": "chinese-perplexity-replay",
        "dataset": {"configs": [{"path": str(fixture), "type": "local"}]},
        "executor_type": "default",
        "work_dir": str(case / "work"),
        "export_path": str(output),
        "export_type": "jsonl",
        "export_shard_size": 0,
        "keep_stats_in_res_ds": True,
        "np": workers,
        "use_cache": False,
        "use_checkpoint": False,
        "skip_op_error": False,
        "adaptive_batch_size": False,
        "auto_op_parallelism": False,
        "debug": args.debug,
        "process": [{"perplexity_filter": {"lang": "zh", "min_ppl": 0,
                                            "max_ppl": max_ppl, "num_proc": workers, "batch_size": 8}}],
    }
    recipe = case / "recipe.json"
    recipe.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(args.checkout), DATA_JUICER_EXTERNAL_MODELS_HOME=str(args.models),
               DATA_JUICER_CACHE_HOME=str(args.output / "dj-cache"), HF_HOME=str(args.output / "hf-cache"),
               HF_HUB_OFFLINE="1", MP_START_METHOD=method, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    start = perf_counter()
    with (case / "run.log").open("wb") as log:
        subprocess.run([sys.executable, "tools/process_data.py", "--config", str(recipe)],
                       cwd=args.checkout, env=env, stdout=log, stderr=subprocess.STDOUT,
                       timeout=180, check=True)
    seconds = perf_counter() - start
    recorded = [json.loads(line) for line in output.read_bytes().splitlines() if line]
    actual = [(row["row_id"], row["__dj__stats__"]["perplexity"]) for row in recorded]
    reference = [row for row in expected if row[1] <= max_ppl]
    assert actual == reference, (len(actual), len(reference), set(actual).symmetric_difference(reference))
    log = (case / "run.log").read_text(encoding="utf-8", errors="replace")
    worker_counts = sorted({int(count) for count in re.findall(r"perplexity_filter_compute_stats \(num_proc=(\d+)\)", log)})
    if workers > 1:
        assert worker_counts == [workers], (method, workers, worker_counts)
    start_methods = sorted(set(re.findall(r"Setting multiprocess start method to '([a-z]+)'", log)))
    worker_names = sorted(set(re.findall(r"(?:Fork|Spawn|ForkServer)PoolWorker-\d+", log)))
    return {"workers": workers, "method": method, "max_perplexity": max_ppl, "rows": len(actual),
            "seconds": seconds, "stats_sha256": hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
            "scoring_worker_counts": worker_counts, "observed_start_methods": start_methods,
            "observed_worker_names": worker_names}


def main(args):
    args.output.mkdir(parents=True)
    rows, controls = build_fixture(args.source)
    fixture = args.output / "input.jsonl"
    fixture.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tokenizer_path = args.models / "zh.sp.model"
    model_path = args.models / "zh.arpa.bin"
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
    model = kenlm.Model(str(model_path))
    expected = [(row["row_id"], native_score(tokenizer, model, row["text"])["perplexity"]) for row in rows]
    reference = {"rows": len(rows), "wikipedia_rows": len(rows) - len(controls),
                 "input_sha256": sha256(fixture), "wiki_response_sha256": sha256(args.source),
                 "weights_sha256": sha256(model_path), "tokenizer_sha256": sha256(tokenizer_path),
                 "kenlm": importlib.metadata.version("kenlm"),
                 "sentencepiece": sentencepiece.__version__,
                 "controls": {tag: native_score(tokenizer, model, text) for tag, text in controls.items()}}
    (args.output / "reference.json").write_text(json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf-8")
    del model
    runs = []
    for max_ppl in args.thresholds:
        for method, workers in (("fork", 1), ("fork", 4), ("spawn", 4)):
            result = run_cli(args, fixture, method, workers, max_ppl, expected)
            runs.append(result)
            print(json.dumps(result), flush=True)
    (args.output / "receipt.json").write_text(json.dumps({**reference, "runs": runs}, indent=2,
                                                        ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkout", "models", "source", "output"):
        parser.add_argument(field, type=lambda value: Path(value).resolve())
    parser.add_argument("--thresholds", nargs="+", type=float, default=(1e30, 1500))
    parser.add_argument("--debug", action="store_true")
    main(parser.parse_args())
