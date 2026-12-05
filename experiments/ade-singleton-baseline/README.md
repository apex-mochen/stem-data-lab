# ADE random baseline on singleton candidate pools

ADE's canonical fixed-pool loader assigns one trajectory per candidate group. After the same seeded shuffle, the existing subset search picks the first group that can extend each quota. For singleton groups this yields the shuffled prefix. The fast path takes that prefix and sorts it by the same candidate ID order before emitting the baseline selector. The mixed-size group algorithm is unchanged.

## Results

The fixed input was 3,840 public OpenThoughts trajectories in a 125,355,676-byte JSONL. Each arm ran in three fresh Windows Python processes, alternating execution order, with seeds 13, 27, and 41 per process. These timings cover the full baseline entry point, including the source scan and SHA-256 check.

| Selection quota | Before | After | Reduction |
| ---: | ---: | ---: | ---: |
| 384 | 254.6 ms | 201.9 ms | 20.7% |
| 1,920 | 470.9 ms | 200.1 ms | 57.5% |

All six quota-and-seed combinations emitted byte-identical selection scripts across runs. For the documented quota of 384, both revisions also realized and published the exact same selection receipt, ordered training rows, and LlamaFactory descriptor for each seed. All published object digests were checked against the stored file bytes. The three Engine checks used one frozen native-tokenizer compilation to isolate the selection change. No model training was run.

The parity script compared 1,044 results and errors across quota boundaries, seeds, blank rows, a wrong row count, and a wrong source digest. [Raw timings and Engine receipts](results.json)

## Reproduce

Prepare the same one-shard 3,840-row fixture with the pinned OpenThoughts Parquet and tokenizer revisions. [Fixture preparation and dependency versions](../ade-long-pool-memory#reproduce)

Set `PYTHONPATH` to the source checkout of ADE for each run. The exact commits are `48bbf14693d38f6e9ae5611a0f72a1d294272059` and `279cfae205d957100a96b6737edcbb8af1e5304b`. Use the same source, input manifest, and local tokenizer in both arms.

```bash
python replay.py --pool ./long-fixture/pool.jsonl --fixture ./long-fixture/input.json \
  --tokenizer ./tokenizer --output ./after --compile
python replay.py --pool ./long-fixture/pool.jsonl --fixture ./long-fixture/input.json \
  --tokenizer ./tokenizer --output ./before --compiled ./after
python parity.py --base ./baseline-ade-checkout
```

For standalone timings, omit `--compile` and `--compiled` and start a fresh process per arm. On Windows the replay also records the process peak working set.
