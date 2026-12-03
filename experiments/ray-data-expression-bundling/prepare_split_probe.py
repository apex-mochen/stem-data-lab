"""Prepare an isolated Ray runtime with an opt-in streaming split probe."""

import argparse
import difflib
import hashlib
import json
import shutil
from pathlib import Path

RULE = Path("data/_internal/logical/rules/bundle_expression_inputs.py")
MODULES = (Path("data/context.py"), Path("data/_internal/logical/optimizers.py"), RULE)
KEY = "expression_bundle_streaming_split_probe"
FIRST_KEY = "expression_initial_split_bundle_bytes"
WRITE_BARRIER = (
    "            if len(logical_ops) == 1 and isinstance(logical_ops[0], Write):"
)
IMPORT = "from ray.data._internal.logical.operators import Filter, MapBatches, Project, Write"


def extend_candidate(source):
    if source.count(IMPORT) != 1 or source.count(WRITE_BARRIER) != 1:
        raise ValueError("unexpected version of the Ray expression bundling candidate")
    replacement = """from ray.data._internal.execution.operators.map_transformer import MapTransformer
from ray.data._internal.logical.operators import (
    Filter,
    MapBatches,
    Project,
    StreamingSplit,
    Write,
)"""
    boundary = """            if (
                split_policy
                and not op.output_dependencies
                and len(logical_ops) == 1
                and isinstance(logical_ops[0], StreamingSplit)
            ):
                safe_suffix.add(op)
                continue
"""
    transformer = (
        """class _SplitPerBlockTransformer(MapTransformer):
    """
        + '"""Apply original Arrow output shaping separately to each input block."""'
        + """

    def apply_transform(self, input_blocks, ctx, report_custom_op_stats, *, clock):
        for block in input_blocks:
            yield from super().apply_transform((block,), ctx, report_custom_op_stats, clock=clock)


class _InitialEstimateBytes(EstimateBytes):
    """
        + '"""Use a smaller byte target for the first completed input bundle."""'
        + """

    def __init__(self, first_bytes, steady_bytes):
        super().__init__(first_bytes)
        self._steady_bytes = steady_bytes

    def rows_needed_from_last_pending_bundle(self, total_pending_rows, last_pending_bundle):
        rows = super().rows_needed_from_last_pending_bundle(total_pending_rows, last_pending_bundle)
        self._min_bytes_per_bundle = self._steady_bytes
        return rows


class BundleExpressionInputs(Rule):
"""
    )
    original = "class BundleExpressionInputs(Rule):\n"
    policy = '        split_policy = plan.context.get_config("expression_bundle_streaming_split_probe")\n'
    suffix = "        safe_suffix = set()\n"
    policy += """        preserve_split_blocks = (
            split_policy == "preserve"
            and len(plan.dag._logical_operators) == 1
            and isinstance(plan.dag._logical_operators[0], StreamingSplit)
        )
        initial_bytes = plan.context.get_config("expression_initial_split_bundle_bytes")
"""
    bundle = "                op._block_ref_bundler = RebundleQueue(EstimateBytes(min_bytes))\n"
    # Keep the wrapper confined to expression stages whose terminal consumer is the split.
    preserve = """                if preserve_split_blocks:
                    if op.get_additional_split_factor() != 1:
                        continue
                    transformer = op.get_map_transformer()
                    op._map_transformer = _SplitPerBlockTransformer(
                        transformer.get_transform_fns(), init_fn=transformer.init
                    )
"""
    measured_bundle = """                if preserve_split_blocks and initial_bytes is not None:
                    if type(initial_bytes) is not int or not 0 < initial_bytes < min_bytes:
                        raise ValueError("the initial split bundle must be smaller than the steady target")
                    op._block_ref_bundler = RebundleQueue(_InitialEstimateBytes(initial_bytes, min_bytes))
                else:
                    op._block_ref_bundler = RebundleQueue(EstimateBytes(min_bytes))
"""
    for marker in (original, suffix, bundle):
        if source.count(marker) != 1:
            raise ValueError("the split probe anchors no longer match the candidate")
    return (
        source.replace(IMPORT, replacement, 1)
        .replace(original, transformer, 1)
        .replace(suffix, policy + suffix, 1)
        .replace(WRITE_BARRIER, boundary + WRITE_BARRIER, 1)
        .replace(bundle, preserve + measured_bundle, 1)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runtime",
        type=Path,
        help="isolated installed Ray tree carrying the review candidate",
    )
    parser.add_argument("candidate", type=Path, help="Ray candidate source checkout")
    parser.add_argument("output", type=Path, help="new runtime directory")
    args = parser.parse_args()
    source = args.candidate / "python" / "ray"
    for path in MODULES:
        if (source / path).read_text(encoding="utf8") != (
            args.runtime / "ray" / path
        ).read_text(encoding="utf8"):
            raise ValueError(
                f"the candidate source and installed runtime differ at {path}"
            )
    shutil.copytree(
        args.runtime, args.output, ignore=shutil.ignore_patterns("__pycache__")
    )
    prior = (source / RULE).read_text(encoding="utf8")
    after = extend_candidate(prior)
    destination = args.output / "ray" / RULE
    destination.write_text(after, encoding="utf8", newline="\n")
    relative = "python/ray/" + RULE.as_posix()
    patch = "".join(
        difflib.unified_diff(
            prior.splitlines(keepends=True),
            after.splitlines(keepends=True),
            "a/" + relative,
            "b/" + relative,
        )
    )
    (args.output / "streaming-split-probe.patch").write_text(
        patch, encoding="utf8", newline="\n"
    )
    (args.output / "probe.json").write_text(
        json.dumps(
            {
                "base_rule_sha256": hashlib.sha256(prior.encode()).hexdigest(),
                "probe_rule_sha256": hashlib.sha256(after.encode()).hexdigest(),
            }
        )
        + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
