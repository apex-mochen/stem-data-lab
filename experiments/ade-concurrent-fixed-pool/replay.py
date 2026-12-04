"""Measure concurrent ADE deliveries against the same pinned OpenThoughts pool."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
from threading import Barrier, Event, local
from time import perf_counter
from unittest.mock import patch

import psutil

from ade.tasks.contracts import (
    ArtifactCompilationRequest,
    ArtifactDelivery,
    EngineArtifactBindingRequest,
)
from ade.tasks.data_selection import fixed_pool
from ade.tasks.data_selection.compiler import compile_artifact
from ade.tasks.data_selection.engine_binding import bind_engine_artifact
from ade.tasks.data_selection.realizer import SelectionRealizer


def check_concurrency():
    def request(key):
        return fixed_pool._build_fixed_pool_cached(
            key, "model", "prompt", 16384, "source", "tokenizer"
        )

    def grouped(key, outcome):
        waiting = Event()
        leader_entered = Event()
        calls = []

        class ObservedFuture(Future):
            def result(self, timeout=None):
                waiting.set()
                return super().result(timeout)

        def build(*args):
            calls.append(args[0])
            leader_entered.set()
            assert waiting.wait(10), "second caller did not wait for the active build"
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with (
            patch.object(fixed_pool, "Future", ObservedFuture),
            patch.object(fixed_pool, "_build_fixed_pool_checked", side_effect=build),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            first = executor.submit(request, key)
            assert leader_entered.wait(10)
            second = executor.submit(request, key)
            if isinstance(outcome, Exception):
                assert first.exception(timeout=12) is outcome
                assert second.exception(timeout=12) is outcome
            else:
                assert first.result(timeout=12) is outcome
                assert second.result(timeout=12) is outcome
        assert key not in {entry[0] for entry in fixed_pool._fixed_pool_builds}
        return calls

    with patch.object(fixed_pool, "_POOL_CACHE_MAX_BYTES", 8):
        assert grouped("failed", ValueError("fixed pool changed")) == ["failed"]
        valid = (b"id", b"row", {})
        with patch.object(
            fixed_pool, "_build_fixed_pool_checked", return_value=valid
        ) as compile_mock:
            assert request("failed") is valid
            assert request("failed") is valid
            compile_mock.assert_called_once()
        oversized = (b"id", b"large training records", {})
        assert grouped("oversized", oversized) == ["oversized"]
        with patch.object(
            fixed_pool, "_build_fixed_pool_checked", return_value=oversized
        ) as compile_mock:
            assert request("oversized") is oversized
            compile_mock.assert_called_once()
        assert fixed_pool._fixed_pool_cache_bytes == 5

    both_building = Barrier(2, timeout=10)

    def independent_build(source, *args):
        both_building.wait()
        return source.encode(), b"train", {}

    with (
        patch.object(
            fixed_pool, "_build_fixed_pool_checked", side_effect=independent_build
        ),
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        builds = [executor.submit(request, key) for key in ("version1", "version2")]
        assert [task.result(timeout=12)[0] for task in builds] == [
            b"version1",
            b"version2",
        ]
    assert not fixed_pool._fixed_pool_builds
    return {
        "failed_build_wakes_waiter_and_retries": True,
        "oversize_shares_active_build_only": True,
        "different_keys_compile_concurrently": True,
    }


def replay(source, tokenizer, fixture_meta, concurrent):
    with source.open("rb") as stream:
        source_sha = file_digest(stream, "sha256").hexdigest()
    with (tokenizer / "tokenizer.json").open("rb") as stream:
        tokenizer_sha = file_digest(stream, "sha256").hexdigest()
    system_prompt = json.loads(fixture_meta.read_text(encoding="utf-8"))[
        "system_prompt"
    ]
    script = (
        "async def select_trajectories(candidate_inventory, select_size, judge):\n"
        "    return [row['trajectory_ids'][0] for row in candidate_inventory][-select_size:]\n"
    ).encode()
    selected_count = 384
    config = {
        "data": {
            "fixed_training_data": str(source),
            "fixed_training_data_sha256": source_sha,
            "pool_size": 3840,
            "dataset_name": "stem_math",
        },
        "base_model": str(tokenizer),
        "prompt_protocol": {
            "mode": "chat_template",
            "system_prompt": {"content": system_prompt},
        },
        "judge_enrichment": {"enabled": False},
        "select_size": selected_count,
    }
    first_lookup = Barrier(concurrent, timeout=20)
    worker = local()
    original_cache = fixed_pool._build_fixed_pool_cached
    original_compile = fixed_pool._compile_fixed_pool
    compilations = []

    def aligned_first_lookup(*args):
        if not worker.requested:
            worker.requested = True
            first_lookup.wait()
        return original_cache(*args)

    def measured_compile(*args):
        started = perf_counter()
        result = original_compile(*args)
        compilations.append(
            {
                "seconds": perf_counter() - started,
                "bytes": len(result[0]) + len(result[1]),
            }
        )
        return result

    def deliver(index, warm=False):
        worker.requested = warm
        request = dict(
            binding_uri=f"run://pool-replay-{index}",
            compiled_kind="data_selection",
            compiled_content=script,
            task_config=config,
            engine_config={"sft": {}},
        )
        started = perf_counter()
        compiled = compile_artifact(
            ArtifactCompilationRequest(
                delivery=ArtifactDelivery(
                    "replay.v1", "selection.py", "data_selection_proposal", script, {}
                ),
                task_config=config,
                planning_decision={},
            )
        )
        initial = bind_engine_artifact(EngineArtifactBindingRequest(**request))
        dataset = initial.input_payload["sft"]["dataset"]
        objects = {item.uri: item.content for item in initial.objects}
        realization = asyncio.run(
            SelectionRealizer().realize(
                compiled.content,
                objects[dataset["candidate_inventory_ref"]],
                objects[dataset["training_data_ref"]],
                select_size=selected_count,
            )
        )
        assert len(realization.selected_rows) == selected_count
        final = bind_engine_artifact(
            EngineArtifactBindingRequest(
                **request,
                final_realization={
                    "schema_version": "ade.data_selection_realization.v1",
                    "selection": realization.selection,
                    "selected_rows": list(realization.selected_rows),
                    "candidate_pool": {"stats": dataset["pool_stats"]},
                },
            )
        )
        digests = {
            item.uri: sha256(item.content).hexdigest()
            for item in (*initial.objects, *final.objects)
        }
        for name, binding in (("initial_payload", initial), ("final_payload", final)):
            digests[name] = sha256(
                json.dumps(binding.input_payload, sort_keys=True).encode()
            ).hexdigest()
        assert len(realization.selection["selected_ids"]) == selected_count
        return {
            "seconds": perf_counter() - started,
            "ordered_rows_sha256": realization.selection["ordered_rows_sha256"],
            "artifact_sha256": digests,
        }

    with (
        patch.object(
            fixed_pool, "_build_fixed_pool_cached", side_effect=aligned_first_lookup
        ),
        patch.object(fixed_pool, "_compile_fixed_pool", side_effect=measured_compile),
        ThreadPoolExecutor(max_workers=concurrent) as executor,
    ):
        started = perf_counter()
        pending = [executor.submit(deliver, index) for index in range(concurrent)]
        cold = [task.result(timeout=180) for task in pending]
        cold_seconds = perf_counter() - started
        cold_compiles = len(compilations)
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        warm = deliver(0, warm=True)
        assert cold_compiles == len(compilations)
        assert warm["artifact_sha256"] == cold[0]["artifact_sha256"]
        assert len({item["ordered_rows_sha256"] for item in cold}) == 1
    return {
        "source_sha256": source_sha,
        "tokenizer_json_sha256": tokenizer_sha,
        "concurrent": concurrent,
        "cold_seconds": cold_seconds,
        "cold_compiles": cold_compiles,
        "peak_working_set_bytes": peak,
        "retained_cache_bytes": fixed_pool._fixed_pool_cache_bytes,
        "selected_rows_per_delivery": selected_count,
        "cold": cold,
        "warm": warm,
        "compilations": compilations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--meta", type=Path)
    parser.add_argument("--concurrent", type=int, default=3)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = (
        check_concurrency()
        if args.check
        else replay(args.source, args.tokenizer, args.meta, args.concurrent)
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
