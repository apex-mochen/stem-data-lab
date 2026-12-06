# Replay Inspect AI scorer abstention on GSM8K

This independently verifies the candidate by xinxuxin. Both Inspect agents processed 20 archived Qwen2.5 tool traces. With a scorer that abstains on unfinished traces, each agent went from four sample errors to zero. Those four traces remained unscored. The other 16 traces kept identical scores, retries and tool records. A fully scored control matched for all 20 traces per agent. Results from two independent candidate runs produced byte-identical receipts. [Inspect AI issue #7017](https://github.com/UKGovernmentBEIS/inspect_ai/issues/7017) · [Candidate PR #7020](https://github.com/UKGovernmentBEIS/inspect_ai/pull/7020)

The harness injects archived calculator calls, observations and a synthetic submit call via Inspect's mock model. A retry uses the reference answer as a controlled second attempt. It reopens the native evaluation logs and verifies native overwrite rescoring for the candidate and fully scored controls.

Use the source revisions in [results.json](results.json) and point PYTHONPATH at each corresponding Inspect src directory in an environment with Inspect dependencies. Save the pinned [public GSM8K tool rollouts](https://github.com/apex-mochen/stem-data-lab/blob/5d507703e07887e1589febc8fde40dd71cee007a/results/gsm8k-tool-rollouts/rollouts.jsonl) as rollouts.jsonl.

    python replay.py rollouts.jsonl out-base --variant base
    python replay.py rollouts.jsonl out-candidate --variant candidate

The scripts produce native evaluation logs and per-sample receipts. See [base](base.json) and [candidate](candidate.json).
