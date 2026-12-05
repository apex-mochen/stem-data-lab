# Verified Analyzer candidate lookup

When ADE publishes a full SFT candidate audit, it now also publishes an index keyed by candidate record ID. The Analyzer package embeds the index and still references the original candidate JSONL through its existing Engine link. The lookup reads only the requested byte ranges, verifies their hashes and identities, and returns the rows in request order. Earlier packages with no index use a streaming scan that checks the pool digest and record count.

## Results

The replay runs the audit publisher, builds the normal Analyzer experiment package, and materializes the candidate JSONL using the normal Analyzer workspace link. Each query comes from the catalog's selected-to-candidate relations and contains ten requests for nine unique rows. The table reports medians of three paired queries per corpus from fresh processes.

| Frozen candidate pool | Verified scan → index lookup | Logical candidate/index read | Audit and manifest publication |
| --- | ---: | ---: | ---: |
| 3,840 OpenThoughts rows | 672.9 → 4.8 ms | 252.87 → 1.25 MB | 1.364 → 1.644 s |
| 7,473 GSM8K train rows | 48.3 → 6.0 ms | 11.61 → 1.31 MB | 0.139 → 0.204 s |

The indexes occupy 0.68 MB and 1.29 MB respectively. The read column counts the pool or the index plus the requested candidate bytes and excludes the Analyzer manifest. This compares the public verified scan and indexed paths of the lookup. It does not compare against a shell search with no integrity checks.

All six pairs matched the published candidate file digest and the complete ordered query outputs, including the repeated ID. A full verification checked 11,313 byte ranges and row hashes in two indexed packages. The public CLI returned the same output as the library entry and returned no rows for an unknown request. The checks rejected changed index bytes, incorrect index bindings, invalid ranges, wrong record identities and changed requested-row bytes. This was an audit, packaging and lookup replay without model training or Analyzer model execution. [Raw paired receipts](results.json)

## Replay

Prepare the Engine dataset and realized selection artifacts using the earlier experiment. [Frozen artifact preparation](https://github.com/apex-mochen/stem-data-lab/tree/325b417bfd87f93f3f4c04c3aa328e7fef89ff40/experiments/ade-json-selector-view#replay)

Run `build.py` with ADE commit `858a08694ef279e1eedc870db7dd522409894757` on the source path to create a legacy package. Run it again with `bb48e545e95a6647e211412ac5e80fe8ca4bcb6f` and a different output directory to create the indexed package. Run `lookup.py` with the second revision on both packages. Repeat with real selected artifacts from the three seeds.

```bash
python build.py --pool ./frozen/training-dataset.jsonl \
  --selection ./realized/selection/13 --output ./build
python lookup.py --build ./build --output ./build/results.json
python verify_index.py ./build
python parity.py
```

Run the replay with the ADE dependencies available. The Windows package harness loads the production packaging and workspace modules without initializing the unrelated Linux-only reward grader. It aborts if the exercised path attempts a POSIX lock. The standalone lookup runs directly.
