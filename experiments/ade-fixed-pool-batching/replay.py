"""Compare ADE pool-to-Engine delivery in fresh processes at fixed inputs."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def row(question, reasoning, final):
    return {"conversations": [
        {"from": "user", "value": question},
        {"from": "assistant", "value": f"<think>\n{reasoning}\n</think>\n#### {final}"},
    ]}


def make_inputs(rollouts_path, training_path, output):
    rollouts_bytes = rollouts_path.read_bytes().replace(b"\r\n", b"\n")
    collection = json.loads(rollouts_path.with_name("collection.json").read_bytes())
    if digest(rollouts_bytes) != collection["rollouts_sha256"]:
        raise ValueError("frozen rollout checksum mismatch")
    rollouts = []
    for case in read_rows(rollouts_path):
        if case["final"] is None:
            continue
        steps = []
        for step in case["steps"]:
            if step["verdict"] == "final":
                break
            steps.append(step["raw"].strip())
            if step.get("observed") is not None:
                steps.append(f"Calculator result: {step['observed']}.")
        rollouts.append(row(case["question"], "\n".join(steps), case["final"]))
    training = []
    for example in read_rows(training_path):
        reasoning, final = example["answer"].rsplit("####", 1)
        training.append(row(example["question"], reasoning.strip(), final.strip()))
    # Exercise sparse source ordinals, the batch boundary and cutoff independently.
    long = row("Verify an oversized training row.", " 1234567890" * 30_000, "1")
    edges = [*training[:128], None, long, rollouts[0]]
    inputs = {"rollouts": rollouts, "gsm8k_train": training, "edges": edges}
    for name, rows in inputs.items():
        payload = "".join(
            json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" if item else "\n"
            for item in rows
        ).encode("utf-8")
        if name == "gsm8k_train":
            (output / "gsm8k_train_raw.jsonl").write_bytes(payload)
            escaped = payload.replace("\u2028".encode(), b"\\u2028")
            (output / "gsm8k_train_escaped.jsonl").write_bytes(escaped)
            # The baseline also splits the Unicode after re-serializing escaped input.
            payload = payload.replace("\u2028".encode(), b"\\n")
        (output / f"{name}.jsonl").write_bytes(payload)
    return {name: sum(item is not None for item in rows) for name, rows in inputs.items()}


def peak_working_set_mib():
    if sys.platform != "win32":
        import resource
        scale = 1024 ** (2 if sys.platform == "darwin" else 1)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged", "paged",
                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
            )
        ]

    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    memory = ctypes.windll.psapi.GetProcessMemoryInfo
    memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    counters = ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    if not memory(process(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError()
    return counters.peak_working_set / 1024 ** 2


def worker(checkout, source, tokenizer, rows, system_prompt="Solve the problem."):
    sys.path.insert(0, str(checkout.resolve()))
    from ade.tasks.contracts import ArtifactCompilationRequest, ArtifactDelivery, EngineArtifactBindingRequest
    from ade.tasks.data_selection.compiler import compile_artifact
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.realizer import SelectionRealizer
    import tokenizers
    import transformers

    source_sha = digest(source.read_bytes())
    count = min(rows, 24)
    script = (
        "async def select_trajectories(candidate_inventory, select_size, judge):\n"
        "    ids = [entry['candidate_id'] for entry in candidate_inventory]\n"
        + ("    return [ids[2381]] + ids[1 - select_size:]\n" if rows > 2400
           else "    return ids[-select_size:]\n")
    ).encode()
    config = {
        "data": {"fixed_training_data": str(source.resolve()), "fixed_training_data_sha256": source_sha,
                 "pool_size": rows, "dataset_name": "stem_math"},
        "base_model": str(tokenizer.resolve()),
        "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": system_prompt}},
        "judge_enrichment": {"enabled": False},
        "select_size": count,
    }
    request = dict(binding_uri="run://ade-pool-benchmark", compiled_kind="data_selection",
                   compiled_content=script, task_config=config, engine_config={"sft": {}})

    def deliver():
        start = time.perf_counter()
        compiled = compile_artifact(ArtifactCompilationRequest(
            delivery=ArtifactDelivery("replay.v1", "selection.py", "data_selection_proposal", script, {}),
            task_config=config, planning_decision={},
        ))
        compile_seconds = time.perf_counter() - start
        engine_input = bind_engine_artifact(EngineArtifactBindingRequest(**request))
        source_seconds = time.perf_counter() - start
        dataset = engine_input.input_payload["sft"]["dataset"]
        objects = {item.uri: item.content for item in engine_input.objects}
        inventory = objects[dataset["candidate_inventory_ref"]]
        training = objects[dataset["training_data_ref"]]
        realization = asyncio.run(SelectionRealizer().realize(script, inventory, training, select_size=count))
        final = bind_engine_artifact(EngineArtifactBindingRequest(**request, final_realization={
            "schema_version": "ade.data_selection_realization.v1",
            "selection": realization.selection,
            "selected_rows": list(realization.selected_rows),
            "candidate_pool": {"stats": dataset["pool_stats"]},
        }))
        seconds = time.perf_counter() - start
        fingerprints = {item.uri: digest(item.content) for item in (*engine_input.objects, *final.objects)}
        fingerprints["input_payload"] = digest(json.dumps(engine_input.input_payload, sort_keys=True).encode())
        fingerprints["final_payload"] = digest(json.dumps(final.input_payload, sort_keys=True).encode())
        selected_data = json.loads(next(item.content for item in final.objects
                                        if item.uri.endswith("selected-examples.json")))
        retained_separator_count = sum(message["value"].count("\u2028") for item in selected_data
                                       for message in item["conversations"])
        assert compiled.content == script
        return {
            "seconds": seconds, "compile_seconds": compile_seconds, "source_seconds": source_seconds,
            "fingerprints": fingerprints, "selected_ids": realization.selection["selected_ids"],
            "stats": dataset["pool_stats"], "selected_u2028_count": retained_separator_count,
        }

    cold = deliver()
    peak_cold = peak_working_set_mib()
    warm = deliver()
    for key in ("fingerprints", "selected_ids", "stats"):
        assert cold[key] == warm[key], key
    assert cold["stats"]["fixed_training_data_sha256"] == source_sha
    print(json.dumps({"cold": cold, "warm": warm, "peak_cold_working_set_mib": peak_cold,
                      "peak_working_set_mib": peak_working_set_mib(),
                      "transformers": transformers.__version__, "tokenizers": tokenizers.__version__}))


def worker_command(checkout, source, tokenizer, rows):
    return [sys.executable, str(Path(__file__).resolve()), "--worker", str(checkout),
            str(source), str(tokenizer), str(rows)]


def replay(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cases = make_inputs(args.rollouts, args.gsm8k_train, args.output)
    report = {"platform": platform.platform(), "python": platform.python_version(),
              "tokenizer_files": {file.name: digest(file.read_bytes())
                                  for file in sorted(args.tokenizer.iterdir()) if file.is_file()},
              "gsm8k_train_sha256": digest(args.gsm8k_train.read_bytes()),
              "threads": args.threads, "rounds": args.rounds, "cases": {}}
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "true",
           "RAYON_NUM_THREADS": str(args.threads)}
    for name, rows in cases.items():
        variants = [("baseline", args.baseline), ("candidate", args.candidate)]
        results = {"baseline": [], "candidate": []}
        for repeat in range(args.rounds if name != "edges" else 1):
            for variant, checkout in (reversed(variants) if repeat % 2 else variants):
                process = subprocess.run(worker_command(checkout, args.output / f"{name}.jsonl",
                                                        args.tokenizer, rows), env=env, check=True,
                                         stdout=subprocess.PIPE, text=True, encoding="utf-8")
                result = json.loads(process.stdout)
                results[variant].append(result)
                print(f"{name} {variant} {repeat + 1}: {result['cold']['seconds']:.3f}s cold", flush=True)
        reference = results["baseline"][0]["cold"]
        for runs in results.values():
            for run in runs:
                for key in ("fingerprints", "selected_ids", "stats"):
                    assert run["cold"][key] == reference[key], (name, key)
        if name == "edges":
            assert reference["stats"]["truncated_rows"] == 1
            assert reference["selected_ids"][-2:] == ["openthoughts-0129", "openthoughts-0130"]
        report["cases"][name] = {"rows": rows, "runs": results, "cold_rows_per_second": {
            variant: rows / statistics.median(run["cold"]["seconds"] for run in runs)
            for variant, runs in results.items()
        }}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    source = args.output / "gsm8k_train_raw.jsonl"
    rows = cases["gsm8k_train"]
    failed = subprocess.run(worker_command(args.baseline, source, args.tokenizer, rows),
                            env=env, capture_output=True, text=True, encoding="utf-8")
    assert failed.returncode and "JSONDecodeError: Unterminated string" in failed.stderr
    passed = subprocess.run(worker_command(args.candidate, source, args.tokenizer, rows), env=env,
                            check=True, capture_output=True, text=True, encoding="utf-8")
    actual = json.loads(passed.stdout)["cold"]
    escaped_source = args.output / "gsm8k_train_escaped.jsonl"
    escaped_result = subprocess.run(worker_command(args.candidate, escaped_source, args.tokenizer, rows), env=env,
                                    check=True, capture_output=True, text=True, encoding="utf-8")
    escaped = json.loads(escaped_result.stdout)["cold"]
    for key in ("candidate_inventory.jsonl", "training_dataset.jsonl", "selected-examples.json",
                "selection-result.json"):
        actual_value, = (value for uri, value in actual["fingerprints"].items() if uri.endswith(key))
        escaped_value, = (value for uri, value in escaped["fingerprints"].items() if uri.endswith(key))
        assert actual_value == escaped_value, key
    assert actual["selected_ids"] == escaped["selected_ids"]
    assert actual["selected_u2028_count"] == escaped["selected_u2028_count"] == 2
    report["raw_unicode"] = {"rows": rows, "u2028_count": source.read_bytes().count("\u2028".encode()),
                             "raw_source_sha256": actual["stats"]["fixed_training_data_sha256"],
                             "escaped_source_sha256": escaped["stats"]["fixed_training_data_sha256"],
                             "baseline_error": failed.stderr.splitlines()[-1],
                             "inventory_training_and_selection_bytes_match": True}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        kwargs = {}
        if len(sys.argv) == 7:
            kwargs["system_prompt"] = json.loads(Path(sys.argv[6]).read_bytes())["system_prompt"]
        worker(*map(Path, sys.argv[2:5]), int(sys.argv[5]), **kwargs)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        for arg in ("baseline", "candidate", "rollouts", "gsm8k_train", "tokenizer", "output"):
            parser.add_argument(arg, type=Path)
        parser.add_argument("--rounds", type=int, default=3)
        parser.add_argument("--threads", type=int, default=4)
        replay(parser.parse_args())
