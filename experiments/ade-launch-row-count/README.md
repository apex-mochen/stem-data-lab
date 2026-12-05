# Count verified SFT rows without parsing the full pack at launch

ADE already knows the selected row count when it publishes the ordered
selection receipt. Training preparation now checks and uses that receipt
to set the checkpoint schedule. It still verifies the actual data and
descriptor bytes and passes a per-attempt copy to LlamaFactory. Bindings
without an ordered receipt count the rows directly in the training file.

| OpenThoughts rows | Pack bytes | Prepare seconds, parent → candidate | Process peak MiB, parent → candidate | Save interval in steps |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 13,019,790 | 0.093 → 0.062 | 145.78 → 114.43 | 96 |
| 1,920 | 64,675,351 | 0.285 → 0.136 | 288.10 → 114.46 | 480 |
| 3,840 | 126,180,051 | 0.526 → 0.231 | 457.13 → 114.13 | 960 |

Parent `108361b`, candidate `6b68ac6`. Each cell is the median of three
fresh Windows Python processes per arm. The timed region includes Engine
localization and verification, creating and validating the launch copy, and
generating the LlamaFactory recipe. The working set is the OS-recorded process
peak from startup through that point. The same input hashes and checkpoint
settings match across all 18 launches. The replay stops at the training
command. It measures the Engine process before the training subprocess runs.

An invalid ordered-receipt count was rejected before command generation even
with a matching byte digest. A legacy receipt still took the full-parse path
and kept the same checkpoint cadence. The separate [24-row native replay](../ade-engine-realized-packs)
also passed against the candidate.

## Reproduce

Prepare the [pinned OpenThoughts JSONL and Qwen tokenizer](../ade-long-pool-memory).
Build the three input packs once with the parent checkout, then run both
checkouts against those same packs. The script uses ADE's actual selector,
object store, launcher and LlamaFactory recipe writer. The Windows harness
provides an import-only shim for the Unix lock in unused Run memory.

```bash
PYTHONPATH="$BASE:$BASE/third_party/llamafactory/src" python replay.py prepare --checkout "$BASE" --model "$TOKENIZER" --source "$POOL" --meta "$META" --packs "$PACKS"
PYTHONPATH="$BASE:$BASE/third_party/llamafactory/src" python replay.py measure --checkout "$BASE" --model "$TOKENIZER" --packs "$PACKS" --count 3840 --output "$OUT/base.json"
PYTHONPATH="$CANDIDATE:$CANDIDATE/third_party/llamafactory/src" python replay.py measure --checkout "$CANDIDATE" --model "$TOKENIZER" --packs "$PACKS" --count 3840 --output "$OUT/candidate.json" --candidate
```

[All runs and checks](results.json) · [Upstream ADE PR](https://github.com/datajuicer/agentic-data-engineering/pull/1)
