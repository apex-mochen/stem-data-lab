"""Run selected upstream test bodies with the matching official Ray wheel."""

import ast
import os
import re
from copy import deepcopy
from pathlib import Path

import pyarrow as pa
import pytest
import ray
from ray.data._internal.logical.operators import Filter, InputData, Project
from ray.data._internal.logical.rules.bundle_expression_inputs import (
    _is_arrow_expression_operator,
)
from ray.data.expressions import col

assert ray.__commit__ == os.environ["RAY_REVIEW_EXPECTED_COMMIT"], ray.__commit__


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
    ctx = ray.data.DataContext.get_current()
    original = deepcopy(ctx)
    ctx.enable_progress_bars = False
    try:
        yield ctx
    finally:
        ray.data.DataContext._set_current(original)


def test_native_expression_eligibility():
    inputs = {"input_dependencies": [InputData([])]}
    assert _is_arrow_expression_operator(Filter(predicate_expr=col("id") > 3, **inputs))
    assert _is_arrow_expression_operator(Project(exprs=[col("id")], **inputs))
    assert not _is_arrow_expression_operator(
        Filter(predicate_expr=col("id") > 3, per_block_limit=1, **inputs)
    )
    assert not _is_arrow_expression_operator(
        Project(exprs=[col("id")], ray_remote_args_fn=dict, **inputs)
    )


checkout = Path(os.environ["RAY_REVIEW_CHECKOUT"]) / "python/ray"
runtime = Path(ray.__file__).resolve().parent
for module in (
    "data/context.py",
    "data/_internal/logical/optimizers.py",
    "data/_internal/logical/rules/bundle_expression_inputs.py",
):
    assert (checkout / module).read_text(encoding="utf8") == (
        runtime / module
    ).read_text(encoding="utf8"), module
source = checkout / "data/tests/test_execution_optimizer_integrations.py"
names = {
    "test_bundle_arrow_expression_inputs",
    "test_expression_bundling_keeps_downstream_batch_boundaries",
    "test_expression_bundling_preserves_shared_upstream_fanout",
}
tree = ast.parse(source.read_text(encoding="utf-8"))
tests = [
    node
    for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name in names
]
assert {node.name for node in tests} == names
# The workflow checks out a pinned upstream source and applies the candidate
# patch before loading these three exact test bodies.
scope = {"pytest": pytest, "pa": pa, "ray": ray, "col": col, "re": re}
exec(compile(ast.Module(body=tests, type_ignores=[]), str(source), "exec"), scope)  # noqa: S102
globals().update({name: scope[name] for name in names})
