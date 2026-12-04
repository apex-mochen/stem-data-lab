"""Replay fixed-pool cache pressure through ADE compilation and Engine binding."""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter
from unittest.mock import patch

import psutil

from ade.tasks.contracts import ArtifactCompilationRequest, ArtifactDelivery, EngineArtifactBindingRequest
from ade.tasks.data_selection import fixed_pool
from ade.tasks.data_selection.compiler import compile_artifact
from ade.tasks.data_selection.engine_binding import bind_engine_artifact
from ade.tasks.data_selection.realizer import SelectionRealizer


def check_cache_limits():
    calls = []
    duplicate_key = Barrier(2, timeout=10)

    def compile_pool(source, model, prompt, cutoff, source_sha256, tokenizer_sha256):
        calls.append(source)
        if source == "parallel":
            duplicate_key.wait()
        return b"i", b"t" * (9 if source == "oversize" else 3), {}

    def request(source):
        return fixed_pool._build_fixed_pool_cached(source, "model", "prompt", 16384, "source", "tokenizer")

    with patch.object(fixed_pool, "_build_fixed_pool_checked", side_effect=compile_pool), patch.object(
        fixed_pool, "_POOL_CACHE_MAX_BYTES", 8
    ):
        request("first")
        request("second")
        request("first")
        request("third")
        assert calls == ["first", "second", "third"]
        assert [key[0] for key in fixed_pool._fixed_pool_cache] == ["first", "third"]
        request("oversize")
        request("oversize")
        assert calls.count("oversize") == 2
        assert [key[0] for key in fixed_pool._fixed_pool_cache] == ["first", "third"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(request, "parallel") for _ in range(2)]
            values = [job.result() for job in jobs]
        assert values[0] is values[1]
        assert calls.count("parallel") == 2
        assert [key[0] for key in fixed_pool._fixed_pool_cache] == ["third", "parallel"]
        assert fixed_pool._fixed_pool_cache_bytes == 8
        with patch.object(fixed_pool, "_POOL_CACHE_MAX_ENTRIES", 1):
            request("last")
            assert [key[0] for key in fixed_pool._fixed_pool_cache] == ["last"]
            assert fixed_pool._fixed_pool_cache_bytes == 4
    return {"byte_lru": True, "entry_lru": True, "oversized_bypass": True, "concurrent_reinsert_accounting": True}


def check_source_and_tokenizer_identity(source, tokenizer):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        model = root / "tokenizer"
        copytree(tokenizer, model)
        pool = root / "pool.jsonl"
        rows = source.read_bytes().splitlines(keepends=True)
        pool.write_bytes(b"".join(rows))
        setup = (str(pool), str(model), "Solve the problem.")
        first_inventory, first_pack, first = fixed_pool.build_fixed_pool(*setup)
        first["source_rows"] = 0
        assert fixed_pool.build_fixed_pool(*setup)[2]["source_rows"] == len(rows)
        template = model / "chat_template.jinja"
        template.write_bytes(template.read_bytes() + b"\nCheck your final answer.\n")
        second_inventory, second_pack, second = fixed_pool.build_fixed_pool(*setup)
        assert second_inventory != first_inventory and second_pack != first_pack
        assert first["fixed_training_data_sha256"] == second["fixed_training_data_sha256"]
        pool.write_bytes(b"".join(reversed(rows)))
        try:
            fixed_pool.build_fixed_pool(*setup, expected_sha256=second["fixed_training_data_sha256"])
        except ValueError as error:
            assert "fixed_training_data_sha256 mismatch" in str(error)
        else:
            raise AssertionError("the old source pin was accepted")
        return {"source_pin_rejected": True, "tokenizer_update_recompiled": True, "stats_copy_isolated": True}


def replay(source, tokenizer, fixture_meta, versions, planned_revisits):
    with source.open("rb") as stream:
        source_sha = file_digest(stream, "sha256").hexdigest()
    system_prompt = json.loads(fixture_meta.read_text(encoding="utf-8"))["system_prompt"]
    script = (
        "async def select_trajectories(candidate_inventory, select_size, judge):\n"
        "    return [row['trajectory_ids'][0] for row in candidate_inventory][-select_size:]\n"
    ).encode()
    count = 384
    total = 3840
    process = psutil.Process()
    original_compile = fixed_pool._compile_fixed_pool
    compilations = []
    for_prompt = {}

    def measured_compile(*args):
        start = perf_counter()
        inventory, training, stats = original_compile(*args)
        compilations.append({
            "seconds": perf_counter() - start, "bytes": len(inventory) + len(training),
        })
        return inventory, training, stats

    def run_one(version):
        configured_prompt = system_prompt if version == 0 else f"{system_prompt}\nRecipe version {version}."
        config = {
            "data": {"fixed_training_data": str(source), "fixed_training_data_sha256": source_sha,
                     "pool_size": total, "dataset_name": "stem_math"},
            "base_model": str(tokenizer),
            "prompt_protocol": {"mode": "chat_template", "system_prompt": {"content": configured_prompt}},
            "judge_enrichment": {"enabled": False},
            "select_size": count,
        }
        request = dict(binding_uri="run://ade-cache-budget", compiled_kind="data_selection",
                       compiled_content=script, task_config=config, engine_config={"sft": {}})
        started = perf_counter()
        compiled = compile_artifact(ArtifactCompilationRequest(
            delivery=ArtifactDelivery("replay.v1", "selection.py", "data_selection_proposal", script, {}),
            task_config=config, planning_decision={},
        ))
        engine = bind_engine_artifact(EngineArtifactBindingRequest(**request))
        dataset = engine.input_payload["sft"]["dataset"]
        objects = {item.uri: item.content for item in engine.objects}
        realization = asyncio.run(SelectionRealizer().realize(
            compiled.content, objects[dataset["candidate_inventory_ref"]],
            objects[dataset["training_data_ref"]], select_size=count,
        ))
        assert len(realization.selected_rows) == count
        binding = bind_engine_artifact(EngineArtifactBindingRequest(**request, final_realization={
            "schema_version": "ade.data_selection_realization.v1",
            "selection": realization.selection,
            "selected_rows": list(realization.selected_rows),
            "candidate_pool": {"stats": dataset["pool_stats"]},
        }))
        seconds = perf_counter() - started
        digests = {item.uri: sha256(item.content).hexdigest() for item in (*engine.objects, *binding.objects)}
        for name, artifact in (("initial_payload", engine), ("final_payload", binding)):
            digests[name] = sha256(json.dumps(artifact.input_payload, sort_keys=True).encode()).hexdigest()
        assert for_prompt.setdefault(version, digests) == digests
        return {
            "version": version, "wall_seconds": seconds, "compiled": len(compilations),
            "last_artifact_bytes": compilations[-1]["bytes"],
            "estimated_cache_bytes": getattr(fixed_pool, "_fixed_pool_cache_bytes", None),
            "selected": count, "ordered_rows_sha256": realization.selection["ordered_rows_sha256"],
            "artifact_sha256": digests,
        }

    recordings = []
    with patch.object(fixed_pool, "_compile_fixed_pool", side_effect=measured_compile):
        for version in [*range(versions), *planned_revisits]:
            row = run_one(version)
            memory = process.memory_info()
            row["rss_after_return_bytes"] = memory.rss
            row["peak_working_set_bytes"] = getattr(memory, "peak_wset", None)
            recordings.append(row)
            print(f"version {version}: {row['wall_seconds']:.2f}s; compile count {row['compiled']}", flush=True)
    return {"source_sha256": source_sha, "phases": recordings, "compiles": compilations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-identity", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--versions", type=int, default=4)
    parser.add_argument("--revisit", type=int, nargs="+", default=[3, 0, 0])
    args = parser.parse_args()
    if args.check:
        result = check_cache_limits()
    elif args.check_identity and args.source and args.tokenizer:
        result = check_source_and_tokenizer_identity(args.source, args.tokenizer)
    elif not args.check_identity and args.source and args.tokenizer and args.meta:
        result = replay(args.source, args.tokenizer, args.meta, args.versions, args.revisit)
    else:
        parser.error("pass --source and --tokenizer, plus --meta for the full replay")
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
