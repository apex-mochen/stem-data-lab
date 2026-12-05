# Chinese perplexity across standalone workers

This replay investigates [Data-Juicer #878](https://github.com/datajuicer/data-juicer/issues/878). It uses Data-Juicer main at [66797fa](https://github.com/datajuicer/data-juicer/commit/66797faf55b76a1e1ac7531a303fbd65883c98c2), Ubuntu 24.04.5, Python 3.12.3, Datasets 4.8.4, KenLM 0.3.0, and SentencePiece 0.2.1.

The input contains the first 64 Chinese Wikipedia records from the pinned snapshot configuration, capped at 512 characters, and 10 controlled examples. Each CLI export is compared row by row with scores from direct SentencePiece tokenization and KenLM scoring. The harness also checks the order of the retained rows.

| Maximum perplexity | Single worker | Four workers, fork | Four workers, spawn |
| --- | ---: | ---: | ---: |
| Effectively unfiltered | 74 | 74 | 74 |
| 1,500 | 51 | 51 | 51 |
| 2,000 (issue threshold) | 57 | 57 | 57 |

All three configurations matched the independent reference for every exported row. The issue's short sample, `支付完成`, scored **2760.8** in the unfiltered runs and in the direct reference. SentencePiece produced `▁ 支付 完成`. KenLM scored three pieces and the end-of-sentence event. The base-10 sequence log-probability was −13.76417, giving `10 ** (13.76417 / 4)` before rounding. The resulting score also exceeds the issue's stated cutoff of 2,000.

The reported 225308.5 was not observed with these weights. This replay covers the pinned main revision and a Linux guest. The reporter's macOS environment, installed release, and local model cache remain unverified.

## Replay

Use an environment that can run Data-Juicer at the pinned revision and install `kenlm==0.3.0` and `sentencepiece==0.2.1` into it. Set `DJ_CHECKOUT` to the absolute path of that checkout. Run the following from the directory containing the replay script. Use a fresh output directory for each run.

```sh
model_rev=3fbe35c83b1a39f420a345b7c96a186c8030d834
model_url="https://huggingface.co/edugp/kenlm/resolve/$model_rev/wikipedia"
mkdir -p models
curl -fL "$model_url/zh.sp.model" -o models/zh.sp.model
curl -fL "$model_url/zh.arpa.bin" -o models/zh.arpa.bin
curl -fL 'https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.zh&split=train&offset=0&length=64' -o zh-rows.json
sha256sum models/zh.sp.model models/zh.arpa.bin zh-rows.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python replay.py "$DJ_CHECKOUT" models zh-rows.json results
python replay.py "$DJ_CHECKOUT" models zh-rows.json results-2000 --thresholds 2000 --debug
```

The expected hashes, direct reference scores, and per-run export digests are in [initial-results.json](initial-results.json) and [threshold-2000-results.json](threshold-2000-results.json). The latter also records the scoring worker counts and the start methods reported by the CLI. The CLI invocation includes the same local models for every process. Published artifacts contain checksums and controlled examples. Wikipedia excerpts and model weights are fetched from their public sources at replay time.

## Reprocessing partially scored inputs

A separate four-row fixture exercises reuse of a previously scored dataset. One row supplies a numeric perplexity, one has no perplexity field, one has an explicit null score, and one has a null stats object. All rows have the same text. The existing score is deliberately set to a distinguishable 225308.5. It represents a supplied value in this fixture.

Current main failed before export with `TypeError: argument of type 'NoneType' is not iterable` in standalone and Ray task execution. Patch `f83a143` recomputes the three missing scores as 2760.8 and preserves the existing numeric score and unrelated statistics. At a 3,000 cutoff, both executors export the same three recomputed rows. Standalone exported JSONL at one and four workers. Ray 2.52.0 exported Parquet with two task workers. Ray JSONL export in this guest also hit a separate pandas 3.1.2 compatibility error.

On the 74-row input with no existing stats, the patched standalone executor exported the same 57 rows in the same order with the same values as main at a cutoff of 2,000. The new regression fails on main and passes with the patch on Ubuntu with Datasets 4.8.4. It also passes on Windows with Datasets 4.8.4 and 5.2.0.

After creating `results-2000` above, point `DJ_FIXED` at the patched checkout and run from this directory.

```sh
export DATA_JUICER_EXTERNAL_MODELS_HOME="$PWD/models"
python prefilled_probe.py "$DJ_FIXED" results-2000/fork-1-2000/recipe.json prefilled-default --workers 4
python prefilled_probe.py "$DJ_FIXED" results-2000/fork-1-2000/recipe.json prefilled-ray --executor ray --workers 2 --export-type parquet
python prefilled_probe.py "$DJ_FIXED" results-2000/fork-1-2000/recipe.json prefilled-filtered --executor ray --workers 2 --export-type parquet --threshold 3000
```

The [output checks](prefilled-results.json) record retained IDs, scores, and the original text-length statistic. The [clean-input check](candidate-clean-results.json) records the full export digests at the issue threshold.
