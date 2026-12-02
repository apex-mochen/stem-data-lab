"""Run the candidate's focused test bodies with a matching Ray wheel on Windows."""

import ast
import copy
import hashlib
import os
import re
import subprocess
from pathlib import Path

import pyarrow as pa
import pytest
import ray
from ray.data._internal.logical.operators import Filter, InputData, Project
from ray.data._internal.logical.rules.bundle_expression_inputs import _is_arrow_expression_operator
from ray.data.expressions import col


SOURCE_COMMIT = os.environ.get("RAY_REVIEW_EXPECTED_COMMIT", "5628a8332dd9f1f8e1b4f4664eeb61f25e6bb798")
PATCH_SHA256 = "0e406632db623dcc4912dd70994b20f4389f0d0ed1bd464b5b1a4bfed0fa30e5"
MODULES = (
    "data/context.py",
    "data/_internal/logical/optimizers.py",
    "data/_internal/logical/rules/bundle_expression_inputs.py",
)
TESTS = {
    "test_bundle_arrow_expression_inputs",
    "test_expression_bundling_keeps_downstream_batch_boundaries",
}


def checkout_test_bodies():
    checkout = Path(os.environ["RAY_REVIEW_CHECKOUT"]).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if revision != SOURCE_COMMIT or ray.__commit__ != revision:
        raise RuntimeError(f"Expected {SOURCE_COMMIT}; source={revision}, wheel={ray.__commit__}")
    patch = Path(__file__).resolve().with_name("ray-expression-bundling.patch")
    if hashlib.sha256(patch.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PATCH_SHA256:
        raise RuntimeError("Unexpected candidate patch")
    subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=checkout, check=True)
    root = checkout / "python" / "ray"
    wheel = Path(ray.__file__).resolve().parent
    for module in MODULES:
        if (wheel / module).read_text(encoding="utf-8") != (root / module).read_text(encoding="utf-8"):
            raise RuntimeError(f"Installed source differs for {module}")
    path = root / "data/tests/test_execution_optimizer_integrations.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cases = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in TESTS]
    if {case.name for case in cases} != TESTS:
        raise RuntimeError("Missing candidate regression tests")
    return compile(ast.Module(body=cases, type_ignores=[]), str(path), "exec")


@pytest.fixture(scope="module")
def ray_start_regular_shared_2_cpus(tmp_path_factory):
    ray.init(
        num_cpus=2,
        include_dashboard=False,
        object_store_memory=128 << 20,
        log_to_driver=False,
        _temp_dir=str(tmp_path_factory.mktemp("ray")),
    )
    try:
        yield
    finally:
        ray.shutdown()


@pytest.fixture
def restore_data_context():
    context = ray.data.DataContext.get_current()
    original = copy.deepcopy(context)
    context.enable_progress_bars = False
    try:
        yield context
    finally:
        ray.data.DataContext._set_current(original)


def test_expression_eligibility_boundaries():
    source = InputData([])
    predicate = col("value") > 3
    inputs = {"input_dependencies": [source]}
    assert _is_arrow_expression_operator(Filter(predicate_expr=predicate, **inputs))
    assert _is_arrow_expression_operator(Project(exprs=[col("value")], **inputs))
    assert not _is_arrow_expression_operator(Filter(fn=lambda r: r["value"] > 3, **inputs))
    assert not _is_arrow_expression_operator(Filter(predicate_expr=predicate, per_block_limit=1, **inputs))
    assert not _is_arrow_expression_operator(Project(exprs=[col("value")], ray_remote_args_fn=lambda: {}, **inputs))


# Windows wheels omit Ray's monorepo test packages. Use the exact assertions,
# pipeline definitions and pytest parametrization from the patched checkout.
exec(checkout_test_bodies())
