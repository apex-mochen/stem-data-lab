import hashlib
import unittest

import numpy as np

from consume_training_epoch import (
    BOS,
    EOS,
    IGNORE,
    PAD,
    assignments,
    consume_batch,
    row_hash,
)
from shared_group_epoch import select_shared_groups


def positions(spans):
    return [p for _, _, begin, end, pos in spans for p in range(pos, pos + end - begin)]


class TrainingEpochTest(unittest.TestCase):
    def test_split_rank_spans_across_groups_and_files(self):
        files = [("a", [3, 2]), ("b", [0, 4])]
        plan = assignments(files, 4, "rows")
        self.assertEqual(
            list(map(positions, plan)), [[0, 1], [2, 3], [4, 5], [6, 7, 8]]
        )
        self.assertEqual(plan[2], [("a", 1, 1, 2, 4), ("b", 1, 0, 1, 5)])

    def test_sparse_ranks_preserve_each_row_once(self):
        for policy in ("files", "rows"):
            with self.subTest(policy=policy):
                plan = assignments([("a", [1]), ("b", [1])], 5, policy)
                self.assertEqual(
                    sorted(p for spans in plan for p in positions(spans)), [0, 1]
                )
                self.assertEqual(sum(not spans for spans in plan), 3)

    def test_shared_groups_only_count_distinct_rank_readers(self):
        plan = [
            [("large", 0, 0, 1, 0), ("one_rank", 0, 0, 1, 1), ("one_rank", 0, 1, 2, 2)],
            [("large", 0, 1, 2, 3)],
        ]
        sizes = {("large", 0): 8, ("one_rank", 0): 8}
        self.assertEqual(select_shared_groups(plan, sizes, 16, 1), [("large", 0)])

    def test_shared_groups_stay_within_budget_and_size_threshold(self):
        plan = [
            [("big", 0, 0, 1, 0), ("small", 0, 0, 1, 1), ("tiny", 0, 0, 1, 2)],
            [("big", 0, 1, 2, 3), ("small", 0, 1, 2, 4), ("tiny", 0, 1, 2, 5)],
            [("big", 0, 2, 3, 6)],
        ]
        sizes = {("big", 0): 16, ("small", 0): 8, ("tiny", 0): 4}
        self.assertEqual(select_shared_groups(plan, sizes, 16, 8), [("big", 0)])
        self.assertEqual(select_shared_groups(plan, sizes, 8, 8), [("small", 0)])
        self.assertEqual(select_shared_groups(plan, sizes, 7, 8), [])

    def test_mask_eos_and_truncation(self):
        rows = [(3, b""), (4, b"A"), (5, b"AB"), (6, b"ABC")]
        tensors = [
            ([BOS, PAD], [EOS, IGNORE]),
            ([BOS, 65], [65, EOS]),
            ([BOS, 65], [65, 66]),
            ([BOS, 65], [65, 66]),
        ]
        expected = hashlib.sha256()
        for (row_id, raw), (x, y) in zip(rows, tensors):
            expected.update(
                row_hash(row_id, raw, np.asarray(x, "<i2"), np.asarray(y, "<i2"))
            )
        actual = hashlib.sha256()
        self.assertEqual(consume_batch(rows, 2, actual), 7)
        self.assertEqual(actual.digest(), expected.digest())
