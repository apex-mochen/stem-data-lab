# Calibrate the ADE math evaluation before the holdout

The previous matched-budget study sent the same 96-token generation cap to
all nine adapters. Most responses reached that cap. This experiment tunes the
prompt and token budget on 24 distinct GSM8K training problems outside the
96 recorded rollouts. It evaluates the base model and one seed-13 adapter from
each of the three selection strategies. The models see identical questions
under each prompt variant. The largest 384-token run supplies the same greedy
prefixes for 64, 128 and 256 tokens.

Development completions often represented answers as a numeric LaTeX box or
a number in bold on the final conclusion line. The first scorer treated
these answers as missing. The revised scorer retains the strict outcome and
also accepts a unique final numeric box or concluding bold number. It
requires an end token and rejects competing numeric markers or trailing
arithmetic. Rescoring uses the frozen completions without further model
calls. In development row 3139, the boxed terminal value 32 matched the
reference and moved from missing to correct. In row 3302, the terminal
box supplied 160 against the reference 400 and moved from missing to
wrong. The two outcomes distinguish answer formatting from correctness.

The selected prompt asks for the final number on a single line and caps
generation at **384 tokens**. It got **28 correct out of 96** balanced
development evaluations, with 7 truncated. The original step-by-step prompt
at the same cap got 20 correct and truncated 11. The selection rule
maximizes correct completed responses, then prefers fewer truncations and
fewer emitted tokens.

The [frozen protocol](development/frozen-protocol.json) binds the scorer,
model, training pack and development outputs. The separate holdout tests
use the 64 official test questions at question hash ranks 1024–1087.
Membership is checked against the normalized training questions and the
three earlier recorded test ranges. The same frozen setting applies to all
previously trained adapters and the base model.

## Frozen holdout results

The base checkpoint and all nine BF16 LoRA adapters each answered the same
64 questions greedily. The adapters share the training token budget and
three paired seeds from the matched-budget study.

| Training selection | Seed 13 | Seed 27 | Seed 41 | Correct / responses |
| --- | ---: | ---: | ---: | ---: |
| Base checkpoint | | | | 12 / 64 (18.75%) |
| Random | 9 | 9 | 8 | 26 / 192 (13.54%) |
| Correct outcome | 8 | 13 | 10 | 31 / 192 (16.15%) |
| Correct outcome and step quality | 11 | 10 | 10 | 31 / 192 (16.15%) |

The step-quality arm tied the correct-outcome arm, with a paired question
bootstrap interval of −2.60 to +3.13 percentage points. It averaged +2.60
points over random selection, with an interval of −1.04 to +6.77.
Intervals resample the 64 questions while keeping the three seeds fixed.
The unadapted checkpoint had the highest observed accuracy. Under the strict
output parser, the base had two correct verdicts and every adapter had one.
The recorded outputs and both verdicts remain available for inspection.

The frozen cohort contains two questions, source rows 220 and 1230, that
also appeared in an earlier calculator rollout set. Neither was used to
calibrate this run. Removing both in an additional analysis produced
17.74% for base, 12.37% for random, and 15.05% for each targeted strategy.
The 64-question report remains the primary analysis.

[Per-run counts, emitted tokens and contrasts](holdout-comparison.json) ·
[Recorded completions and token IDs](holdout-results.tar.gz) ·
[Offline Inspect and lineage replay receipt](replay-receipt.json)

The [full Piccolo blind panel](REVIEW.md) covers all 17 frozen step decisions.
Independent human verdicts are still pending. These holdout numbers concern
selection on one candidate pool and one model checkpoint.

## Reproduce

Use the checkpoint and training receipts from the
[matched-budget study](../ade-matched-llamafactory). Set `GSM8K` to the pinned
train and test directory, `MODEL` to the verified Qwen checkpoint,
`PACKS` to the matched selection pack and `RUNS` to the directory containing
the three training seeds. The experiment used the same Python, CUDA and
package versions as the matched-budget study.

```bash
EXP=experiments/ade-generation-calibration
SRC=experiments/ade-trajectory-selection
COMMON=(--gsm8k "$GSM8K" --collection "$SRC/collection.json"
        --rollouts "$SRC/train-rollouts.jsonl" --model "$MODEL"
        --packs "$PACKS" --runs "$RUNS" --device cuda)

python "$EXP/study.py" develop "${COMMON[@]}" --output ./development
HASH=$(sha256sum ./development/frozen-protocol.json | cut -d' ' -f1)
python "$EXP/study.py" holdout "${COMMON[@]}" --output ./holdout \
  --protocol ./development/frozen-protocol.json --protocol-sha256 "$HASH"
```

To replay the scoring change with no generator calls, copy
`initial-protocol.json` as `frozen-protocol.json` and decompress
`initial-results.json.gz` as `development-results.json` in a directory
with the published `development-cohort.json`. Use the `rescore` phase with
that initial protocol and its SHA-256.

To compare the recorded holdout and replay its verdicts, extract
`holdout-results.tar.gz` into an empty directory. Set `PRIOR_ROLLOUTS` to
the [earlier calculator rollout file](https://github.com/apex-mochen/stem-data-lab/blob/3ca5f0cbd2d4140c93bc736cae59fffc20149b59/results/gsm8k-tool-rollouts/rollouts.jsonl).
Set `CURATION` to a checkout of
[LLM Data Curation Lab](https://github.com/apex-mochen/llm-data-curation-lab/tree/f4c22d05e2af24fb54c09971e0919c9d80d026b1).
Install Inspect AI at the version recorded in the replay receipt and
`tokenizers==0.22.2`.

```bash
mkdir ./recorded-holdout
tar -xzf "$EXP/holdout-results.tar.gz" -C ./recorded-holdout
python "$EXP/compare_holdout.py" ./recorded-holdout ./comparison.json \
  --prior-tool-rollouts "$PRIOR_ROLLOUTS"
python "$EXP/replay.py" ./recorded-holdout "$EXP/development/frozen-protocol.json" \
  experiments/ade-matched-llamafactory/results.json "$CURATION" ./replay \
  --tokenizer "$MODEL/tokenizer.json"
```
