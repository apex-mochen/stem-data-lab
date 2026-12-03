"""Exercise the compiler-to-Builder source-pin boundary on Linux."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys


def check(ade, *, config_only):
    sys.path.insert(0, str(ade.resolve()))
    from ade.harness.experiment_config import ExperimentConfigCompiler
    from ade.tasks.registry import TaskRegistry

    def expect_error(action, fragment):
        try:
            action()
        except ValueError as error:
            if fragment not in str(error):
                raise
        else:
            raise AssertionError(f"expected source pin rejection containing {fragment!r}")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model").mkdir()
        (root / "model/tokenizer_config.json").write_text(
            json.dumps({
                "chat_template": "{% for message in messages %}{{ message.content }}{% endfor %}",
                "eos_token": "</s>",
            }),
            encoding="utf8",
        )
        (root / "system.txt").write_text("Solve the problem.\n", encoding="utf8")
        source = root / "pool.jsonl"
        original = b'{"candidate":"A"}\n{"candidate":"B"}\n'
        replacement = b'{"candidate":"B"}\n{"candidate":"A"}\n'
        source.write_bytes(original)
        digest = hashlib.sha256(original).hexdigest()
        for name in ("validation", "test"):
            (root / f"{name}.jsonl").write_text("{}\n", encoding="utf8")

        config = {
            "base_model": "model",
            "base_model_protocol": {"thinking": {"mode": "disabled", "reasoning_parser": "none"}},
            "prompt_protocol": {"mode": "chat_template", "system_prompt": "basic"},
            "data": {
                "fixed_training_data": "pool.jsonl",
                "pool_size": 2,
                "dataset_name": "replay",
                "validation": ["validation"],
                "test": ["test"],
            },
        }
        prompts = {"sft": {"basic": {"id": "basic", "path": "system.txt"}}}
        benchmarks = {
            name: {
                "domain": "math",
                "usage": name,
                "task": name,
                "protocol": "replay",
                "artifact": {"path": f"{name}.jsonl", "split": name},
                "profiles": {
                    profile: {"num_samples": 1}
                    for profile in ("online_eval", "offline_validation", "operator_test")
                },
            }
            for name in ("validation", "test")
        }
        compiler = ExperimentConfigCompiler(TaskRegistry(), project_root=root)

        def resolve(payload):
            return compiler._resolved_task_config(
                "data_selection", payload, benchmark_catalog=benchmarks, prompt_catalog=prompts,
            )

        unpinned = resolve(config)
        assert "fixed_training_data_sha256" not in unpinned["data"]
        test_config = deepcopy(config)
        test_config["data"]["fixed_training_data_sha256"] = digest.upper()
        pinned = resolve(test_config)
        assert pinned["data"]["fixed_training_data_sha256"] == digest

        test_config["data"]["fixed_training_data_sha256"] = "0" * 63
        expect_error(lambda: resolve(test_config), "64-digit SHA-256")
        outcome = {
            "compiler_normalizes_valid_uppercase_pin": True,
            "compiler_rejects_malformed_pin": True,
        }
        if config_only:
            return outcome

        from ade.agent_runtime.context import _data_selection_training_context

        def builder_payload(task):
            state = SimpleNamespace(task=SimpleNamespace(config=task))
            files = _data_selection_training_context(state)
            assert len(files) == 1
            assert files[0].path == "task/training-data.jsonl"
            return files[0].content

        assert builder_payload(pinned) == original
        source.write_bytes(replacement)
        expect_error(lambda: builder_payload(pinned), "fixed_training_data_sha256 mismatch")
        assert builder_payload(unpinned) == replacement
        test_config["data"]["fixed_training_data_sha256"] = hashlib.sha256(replacement).hexdigest()
        assert builder_payload(resolve(test_config)) == replacement

        outcome.update({
            "builder_rejects_same_path_same_size_replacement_under_old_pin": True,
            "builder_accepts_legacy_config_and_updated_pin": True,
        })
        return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ade", type=Path)
    parser.add_argument("--config-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.ade, config_only=args.config_only), indent=2))
