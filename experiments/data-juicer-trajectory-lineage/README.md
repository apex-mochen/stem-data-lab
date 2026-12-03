# Verify Data-Juicer trajectory lineage with empty partitions

This replay tests the combined production code from Data-Juicer PR #1334
(message lineage) and PR #1338 (the Arrow history schema). The source is the
same 20 frozen model rollouts used in the review and repair workflow.

The input adds one empty conversation at the beginning of each of four
six-row partitions. For populated rows the check builds the expected raw
message indices directly from the user question, model outputs and tool
observations. It compares every normalized record and source index across
one worker and four workers.

Prepare a separate Data-Juicer checkout from commit 3d9c8e0 (#1334). Cherry-pick
c7da1c6 (#1338), retaining both sets of tests in the shared test file. Run with
that checkout on PYTHONPATH and its normal mapper dependencies installed.

~~~bash
python experiments/data-juicer-trajectory-lineage/verify_map.py results/gsm8k-tool-rollouts/rollouts.jsonl runs/dj-lineage-check.json
~~~

All 24 cases matched. The combined mapper test suite passed 15 cases.
See the [recorded replay evidence](results.json).
