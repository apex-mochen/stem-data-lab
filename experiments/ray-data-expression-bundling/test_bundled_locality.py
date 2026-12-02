from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from ray.data._internal.execution.bundle_queue import (
    EstimateBytes,
    EstimateSize,
    RebundleQueue,
)
from ray.data._internal.execution.operators.task_pool_map_operator import (
    TaskPoolMapOperator,
)
from ray.data._internal.logical.operators import Filter, InputData, MapBatches
from ray.data._internal.logical.rules.bundle_expression_inputs import (
    BundleExpressionInputs,
)
from ray.data.expressions import col


@pytest.mark.parametrize(
    "enabled,initial,expected",
    [
        (False, {}, {}),
        (True, {}, {"scheduling_strategy": "DEFAULT"}),
        (True, {"scheduling_strategy": "SPREAD"}, {"scheduling_strategy": "SPREAD"}),
    ],
)
def test_bundled_placement_preserves_explicit_strategy(enabled, initial, expected):
    operator = Mock(spec=TaskPoolMapOperator)
    operator.output_dependencies = []
    operator.input_dependencies = [
        SimpleNamespace(_logical_operators=[Mock(spec=MapBatches)])
    ]
    operator._logical_operators = [
        Filter(predicate_expr=col("id") >= 1, input_dependencies=[InputData([])])
    ]
    operator._block_ref_bundler = RebundleQueue(EstimateSize(0))
    operator._ray_remote_args = initial.copy()
    configuration = {
        "expression_min_bytes_per_bundle": 512 << 10,
        "expression_bundle_prefer_locality": enabled,
    }
    plan = SimpleNamespace(
        context=SimpleNamespace(max_errored_blocks=0, get_config=configuration.get),
        dag=SimpleNamespace(post_order_iter=lambda: iter([operator])),
    )
    assert BundleExpressionInputs().apply(plan) is plan
    assert isinstance(operator._block_ref_bundler._strategy, EstimateBytes)
    assert operator._ray_remote_args == expected
