# Bounded reads for adjacent ADE candidate records

This prototype tests merging adjacent records in a verified candidate lookup. The reader retains the normal record-by-record path for requests with fewer than 16 distinct IDs. Larger requests may read consecutive ranges together. Each window is bounded at 256 KiB, with individually larger records fetched on their own. Every candidate still goes through its own digest and ID check. [ADE #1](https://github.com/datajuicer/agentic-data-engineering/pull/1) · [Patch](read-windows.patch)

Nine interleaved pairs compare the same frozen GSM8K and OpenThoughts Analyzer packages on a local Windows disk. Each layout reads 384 candidates and repeats the first ID of each page. Large pages request 32 consecutive pool rows in shuffled presentation order. The short-page layout uses the actual 384 selected IDs in delivery order with eight distinct IDs per page. Timings include opening the pinned lookup session and reading its complete sequence of pages.

| Pool and layout | Candidate file reads before → after | Median ms before → after |
| --- | ---: | ---: |
| GSM8K, 32-row adjacent pages | 384 → 12 | 13.60 → 10.68 |
| GSM8K, 8-row selection pages | 384 → 384 | 12.65 → 12.72 |
| OpenThoughts, 32-row adjacent pages | 384 → 124 | 83.35 → 89.04 |
| OpenThoughts, 8-row selection pages | 384 → 384 | 92.14 → 78.25 |

The total candidate bytes read and ordered response digests match in all four comparisons. The adjacent lookup saves reads in both pools, with mixed latency results on this disk. The short OpenThoughts timings vary despite unchanged read counts, so they do not establish a speedup. Independent controls verify repeated IDs, reject a same-length change to a requested row inside a merged read, accept the restored bytes, and reproduce results through the legacy scan path. [Raw timings](bounded-results.json) · [Controls](controls.json)

## Replay

Use `ade/tasks/data_selection/candidate_lookup.py` from ADE `3dc1969388268b644e3cc5c57dbcff7363e8346c` as the original. Apply `read-windows.patch` to a separate checkout to obtain the revision. Both read-only replay scripts use the Python standard library. Reuse the two Analyzer package directories from the earlier lookup experiment. [Generate the frozen Analyzer packages](https://github.com/apex-mochen/stem-data-lab/tree/81eba3b4d7a31615d34d17ba77e3fe872276cfc9/experiments/ade-review-lookup-session)

```sh
python replay.py --gsm8k "$GSM8K_EXPERIMENT" --openthoughts "$OPENTHOUGHTS_EXPERIMENT" \
  --original "$ORIGINAL_MODULE" --revision "$REVISED_MODULE" --repeats 9 --output results.json
python controls.py "$REVISED_MODULE" "$GSM8K_EXPERIMENT" controls.json
```
