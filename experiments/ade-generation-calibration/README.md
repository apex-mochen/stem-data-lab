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
calls.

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

[Piccolo full blind panel](REVIEW.md)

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
