"""Check the exact-epoch preflight against Accelerate's distributed sampler."""

from collections import Counter
from itertools import product

from accelerate.data_loader import BatchSamplerShard
from torch.utils.data import BatchSampler

from ade.tasks.data_selection.llamafactory_prompt_protocol import validate_sft_batch_layout


def check():
    tested = accepted = 0
    for rows, batch_size, workers, even in product(range(1, 41), range(1, 11), range(2, 7), (False, True)):
        shards = [
            list(BatchSamplerShard(BatchSampler(range(rows), batch_size, False), workers, rank, even_batches=even))
            for rank in range(workers)
        ]
        appearances = Counter(index for shard in shards for batch in shard for index in batch)
        exact = appearances == Counter(range(rows)) and len({len(shard) for shard in shards}) == 1
        try:
            validate_sft_batch_layout(
                {"accelerator_config": {"even_batches": even}},
                train_count=rows,
                per_device_batch_size=batch_size,
                world_size=workers,
            )
            permitted = True
        except ValueError:
            permitted = False
        if permitted != exact:
            raise AssertionError(f"{rows=} {batch_size=} {workers=} {even=} {exact=} {permitted=}")
        tested += 1
        accepted += permitted
    print(f"{tested} distributed layouts matched the native sampler ({accepted} exact layouts)")


if __name__ == "__main__":
    check()
