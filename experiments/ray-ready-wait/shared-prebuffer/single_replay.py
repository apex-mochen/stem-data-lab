"""Shared score and budget probes from the first-output replay."""

import pyarrow.compute as pc
from ray.data._internal.experimental.execution.operators.actor_pool_map_operator import (
    ExperimentalActorPoolMapOperator,
)


MIB = 1 << 20
MASTER = "83dd2a2b2abf367a965d3a669a4c6a070e962520"
PATTERN = r"[ \t\r\n]+"


class NormalizeNews:
    def __call__(self, batch):
        text = pc.ascii_trim_whitespace(
            pc.replace_substring_regex(batch["text"], PATTERN, " ")
        )
        return batch.set_column(1, "text", text).append_column(
            "length", pc.utf8_length(text)
        )


def observe_budgets():
    metrics = {"grants": 0, "first_prebuffer": None, "byte_only_stalls": 0}
    pull_budget = ExperimentalActorPoolMapOperator._actor_pull_budget
    relieve = ExperimentalActorPoolMapOperator.relieve_backpressure_deadlock

    def measured_budget(op, actor_id):
        result = pull_budget(op, actor_id)
        if metrics["first_prebuffer"] is None:
            store = op.resource_bank.live_object_store(actor_id=actor_id)
            if store.num_prebuffered_output_blocks:
                metrics["first_prebuffer"] = {
                    "prebuffered_bytes": store.num_prebuffered_output_bytes,
                    "prebuffered_blocks": store.num_prebuffered_output_blocks,
                    "bytes_to_read": result.bytes_to_read,
                    "blocks_to_read": result.blocks_to_read,
                    "byte_limit": op.max_output_bytes_for_actor(actor_id=actor_id),
                    "block_limit": op.max_outputs_for_actor(actor_id=actor_id),
                }
        if result.bytes_to_read <= 0 < result.blocks_to_read:
            metrics["byte_only_stalls"] += 1
        return result

    def measured_grant(op):
        granted = relieve(op)
        metrics["grants"] += int(granted)
        return granted

    ExperimentalActorPoolMapOperator._actor_pull_budget = measured_budget
    ExperimentalActorPoolMapOperator.relieve_backpressure_deadlock = measured_grant
    return metrics
