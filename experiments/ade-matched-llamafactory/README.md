# Fixed-budget ADE SFT on frozen math rollouts

This experiment delivers ADE Engine selections to the vendored LLaMA
Factory SFT trainer and evaluates the resulting Qwen2.5-0.5B-Instruct
adapters on a disjoint GSM8K subset. The 96 captured rollouts are the same
ones used in the [trajectory selection experiment](../ade-trajectory-selection).
The 74 rollouts with a final answer enter the candidate pool. All 74 are
checked against the official train split and the frozen capture hashes.

The seed-173 random selection fixes the budget. The outcome arm prefers
correct final answers. The trajectory-quality arm prefers correct answers
and then fewer protocol errors, useful tool use, and fewer repeated actions.
Piccolo's existing train-only decision score adds a small priority penalty
when a scored step has mean unhelpful probability of at least 0.5.
Unscored examples receive zero Piccolo penalty. The model signals come
from the [published Piccolo audit](../ade-trajectory-selection/piccolo-audit).
Independent human adjudication of those signals is pending.

Both constrained selections match all four random-arm totals: example
count, input tokens, supervised tokens, and processed tokens after padding.
Preprocessing calls the vendored LLaMA Factory SFT processor using the
same Qwen template and system instruction as training. With one example
per microbatch, the trainer pads to the next multiple of eight. Its
reported token count includes those padding positions. No examples are
truncated or split to achieve budget equality.

The evaluation uses the official GSM8K test questions at question hash
ranks 640 through 767. It checks normalized question overlap with the
full GSM8K train split. Greedy generation uses the first 32 items of that
frozen subset at a 96-token cap. Teacher-forced final-answer NLL covers all
128 questions. A paired bootstrap resamples identical held-out questions
and measures sensitivity to question selection within a shared training
seed. A lower answer NLL is distinct from a gain in generated-answer
accuracy.

## Measured results

All nine adapters trained for 12 optimizer steps. Each run processed
2,776 padded input tokens. The cached Arrow datasets independently matched
the frozen row and label hashes for 2,716 unpadded input tokens and 605
supervised tokens in each arm. A second seed-13 random run reproduced the
adapter SHA-256 exactly. The outcome and trajectory-quality arms shared
20 of 24 examples and each selected 16 correct rollouts. The random arm
selected six correct rollouts.

| Training seed | Random | Final-answer correctness | Trajectory quality |
| --- | ---: | ---: | ---: |
| 13 | 1.8438 | 1.9011 | 1.9190 |
| 27 | 1.8468 | 1.8632 | 1.9310 |
| 41 | 1.8385 | 1.8820 | 1.8716 |
| Mean | **1.8430** | 1.8821 | 1.9072 |

The metric is held-out final-answer negative log likelihood in nats per
token, with 128 questions per adapter. The unadapted model scored 2.3328
under the same prompt. Trajectory quality had a higher NLL than random
at all three seeds and a lower NLL than the correctness-only arm at one
seed. These comparisons cover one frozen pool and one LoRA recipe with
a 605-token supervision budget.

At the planned 96-token decoding cap, all nine adapters answered zero of
32 generation questions correctly. Between 29 and 31 generations in each
adapter run reached the cap without an end token.

A follow-up at 256 tokens reused the same 32 questions and seed-13
adapters. The base, random, correctness-only and trajectory-quality runs
answered 0, 0, 1 and 2 questions correctly, respectively. They ended
without an end token on 20, 15, 15 and 16 questions. This cap was chosen
after observing truncation at 96 tokens. The small counts and the remaining
truncation leave the generation comparison inconclusive.
[Longer-cap generation receipts](generation-cap-diagnostic.json)

[Training and paired evaluation receipts](results.json) ·
[Held-out predictions](heldout-predictions.json) ·
[Actual Arrow label audit](materialized-labels.json) ·
[Frozen data and selection receipt](data-receipt.json)

## Does the Piccolo penalty change the training pack?

The [full-coverage follow-up](PICCOLO-SELECTION.md) scores every eligible
calculator action and constructs minimum- and maximum-risk packs at identical
token, outcome and calculator-coverage budgets. The published pack already
minimized this score. The higher-risk control replaces four examples and
passes the native LlamaFactory input and label budget checks.

We reconstructed the 74 candidates and their LLaMA Factory tokenization,
then solved the published objective with and without the one-point
Piccolo penalty. Both optimizations proved optimal at the same 24 rows,
2,716 input tokens, 605 supervised tokens and 2,776 padded tokens.
Both selected the **same 24 rows in the same order**, and the ADE Engine
delivered byte-identical training data. The original binding also matched
the published receipt. The previous training contrast therefore measures
the broader trace policy and final-outcome priorities. The Piccolo penalty
made no independent change to the data in that contrast.

Seventeen candidates contained a calculator action. Twelve had a Piccolo
score and one reached the 0.5 threshold. The selected pack contained nine
calculator trajectories, seven scored, with none flagged. We bounded all
possible binary scores for the five unscored eligible cases. Flagging
both unscored cases inside the pack and leaving the three outside neutral
maximizes the relative penalty against every competing pack. Even under
that assignment the original pack remained optimal. The bound keeps the
already-scored cases fixed.

Of the 24 selected trajectories, seven could change the optimal pack if
they individually received a one-point penalty. Six had **no calculator
action**, so the current step rubric cannot score them. The remaining
case is already in the independent review panel. The sensitivity result
concerns optimal selections. It gives no human verdict, score accuracy
estimate, or new training outcome.

[Exact selector replay and candidate-level results](piccolo-selection-audit.json) ·
[Independent review protocol](../ade-generation-calibration/REVIEW.md)

## Matched teacher-context trial

This follow-up reads the six [verified reference repairs](../ade-trajectory-selection#recovering-evidence-from-terminal-only-trajectories)
from the Curation Lab snapshot. It preserves the 24 source IDs and order
of the original trace-quality pack. Eighteen original trajectories serve
as identical anchors. For each edited row, both variants use the verified
final answer as the supervised target and add the same intermediate teacher
arithmetic to the question context. Both omit the last calculation.
The only assigned intervention is replacing the first observed intermediate
number by a neighboring incorrect number in the control.

ADE compiled, selected, and bound both versions. Two independent builds
produced identical receipts. Per row, the variants have identical input
lengths and identical supervised token IDs. Each run receives 3,040 input,
601 supervised and 3,112 padded input tokens. Evaluation uses 32 questions
chosen from the preset hash-rank window independently of training results
and filters overlap with official training and recorded earlier evaluations.
The published preparation receipt fixes the question identities, exact
training contents and original 384-token evaluation protocol before training.
The evaluated prompt supplies the question without calculator context.

[Frozen ADE delivery and evaluation receipt](teacher-context/data-receipt.json) ·
[Locked 32-question cohort](teacher-context/holdout.json)

| First training observation | Seed 13 | Seed 27 | Seed 41 | Correct / responses |
| --- | ---: | ---: | ---: | ---: |
| Verified | 5 | 6 | 6 | 17 / 96 (17.71%) |
| Perturbed | 5 | 4 | 5 | 14 / 96 (14.58%) |

The contrast was +3.13 percentage points, with a 95% paired question
bootstrap interval of −1.04 to +7.29 points conditional on the three
training seeds. Mean reference-number NLL differed by −0.0030 nats/token,
with an interval of −0.0189 to +0.0118. Strict answer extraction yielded
two correct outputs in verified and one in perturbed. The experiment
has six edited training cases and a 32-question evaluation cohort.
It leaves downstream gains from the correct observation uncertain.

The actual LLaMA Factory Arrow labels reproduced the frozen row hashes.
All six adapters used the vendored BF16 CUDA SFT workflow and completed
12 updates at the same padded budget. On seed 13, a clean checkout rebuilt
the pack and retrained both variants with identical adapter SHA-256.

[Paired comparison and question-level outcomes](teacher-context/comparison.json) ·
[Raw evaluation outputs and trainer receipts](teacher-context/runs.zip) ·
[Materialized label check](teacher-context/materialized-labels.json) ·
[Clean training rerun](teacher-context/training-repeat.json)

The archive expands to the same layout as the `execute` output and can be
used as `./teacher-runs` for offline result verification.

```bash
python "$EXP/teacher_context_trial.py" --ade "$ADE" --model "$MODEL" prepare \
  --curation "$CURATION_LAB" --data "$GSM8K" --output ./teacher-pack
python "$EXP/teacher_context_trial.py" --ade "$ADE" --model "$MODEL" execute \
  --packs ./teacher-pack --runs ./teacher-runs
python "$EXP/teacher_context_report.py" ./teacher-pack ./teacher-runs ./teacher-comparison.json
```

## No-calculator-evidence control

The control deletes the calculator note on the same six edited rows.
The 18 anchors, all 24 source IDs and their order, the assistant targets,
and the 601 supervised token IDs stay fixed. ADE compiles and binds this
version using the same source repair snapshot. The control has 2,712 input
tokens and 2,776 padded tokens per epoch. Deleting evidence also shortens
the prompt, so the input-token lengths differ from the two earlier arms.

This follow-up reuses the same 32 already evaluated questions, generation
protocol, model and three training seeds. The comparison asks whether
verified context improved results relative to removing the note and whether
corrupting one observation lowered results relative to the same control.
It is a paired follow-up on the original cohort.

| Calculator evidence | Seed 13 | Seed 27 | Seed 41 | Correct / responses |
| --- | ---: | ---: | ---: | ---: |
| Verified | 5 | 6 | 6 | 17 / 96 |
| Perturbed | 5 | 4 | 5 | 14 / 96 |
| None | 4 | 5 | 3 | 12 / 96 |

Verified context exceeded the no-evidence control by **5.21 percentage
points**, with a 95% paired question-bootstrap interval of +1.04 to
+10.42 points conditional on the three seeds. Four questions accounted
for the five extra correct responses. Perturbed context exceeded the
control by 2.08 points, with an interval of −2.08 to +7.29. Both
reference-number NLL intervals included zero. The earlier verified versus
perturbed interval also included zero, leaving the gain attributable to
observation correctness uncertain. The same cohort had already been
evaluated, so the follow-up gives no independent replication.

Both control packs reproduced the same receipt. The trainer materialized
all 24 expected tokenized rows and reported 2,776 padded tokens per run.
Independent seed-13 training reproduced the adapter SHA-256.

[No-evidence delivery receipt](teacher-control/data-receipt.json) ·
[Three-arm comparison and per-question outcomes](teacher-control/comparison.json) ·
[Raw control results](teacher-control/runs.zip) ·
[Materialized token labels](teacher-control/materialized-labels.json) ·
[Independent training repeat](teacher-control/training-repeat.json)

```bash
python "$EXP/teacher_context_control.py" prepare --ade "$ADE" --model "$MODEL" \
  --curation "$CURATION_LAB" --output ./control-pack
python "$EXP/teacher_context_control.py" execute --ade "$ADE" --model "$MODEL" \
  --packs ./control-pack --runs ./control-runs
python "$EXP/teacher_context_control.py" compare --packs ./control-pack \
  --runs ./control-runs --prior-runs ./teacher-runs --output ./control-comparison.json
```

## Independent teacher-context replication

The [committed cohort](teacher-replication/cohort.json) contains 96 GSM8K
test questions from a fixed hash-rank window. It excludes normalized
matches with official training questions, the preceding comparison and
the recorded earlier GSM8K evaluations listed in the
[protocol](teacher-replication/protocol.json). Both files were published
and verified before inference. The protocol pins all nine previously
trained adapters and both training pack receipts.

The evaluation keeps the same answer-only prompt, 384-token cap and
end-token scoring. The replication uses batches of 32 on one CUDA device
for every checkpoint. The primary comparison is verified context
versus no evidence. Verified versus perturbed and perturbed versus no
evidence are secondary. Intervals pair questions across all arms and
keep the three training seeds fixed.

| Calculator evidence | Seed 13 | Seed 27 | Seed 41 | Correct / responses |
| --- | ---: | ---: | ---: | ---: |
| Verified | 18 | 12 | 15 | 45 / 288 |
| Perturbed | 14 | 15 | 15 | 44 / 288 |
| None | 12 | 13 | 14 | 39 / 288 |

The primary difference was +2.08 percentage points, with a paired 95%
interval of 0.00 to +4.51 points. Verified versus perturbed was +0.35
points (−2.43 to +3.47). All three number-NLL intervals included zero.
The strict output parser counted zero correct in each arm. The replication
puts the earlier +5.21-point estimate in context and leaves the effect of
observation correctness uncertain.

Native Inspect rescored all 864 outputs with the strict and extended
parsers, verifying 1,728 scores without model calls. The content-addressed
Curation Lab snapshot rebuilt with the same digest. The earlier native
replay also reproduced its existing receipt after the replay helper was
shared.

[Paired comparison](teacher-replication/comparison.json) ·
[Generation outputs and training receipts](teacher-replication/runs.zip) ·
[Inspect and Curation Lab replay receipt](teacher-replication/replay-receipt.json)

Use the original local checkpoint directories from the teacher and control
training runs. The published result archives contain training receipts
and predictions. The separate Inspect replay can score those recorded
predictions offline and verifies the generated token IDs and stop boundary.

```bash
python "$EXP/teacher_context_replication.py" freeze --data "$GSM8K" --output ./replication-plan
python "$EXP/teacher_context_replication.py" execute --freeze ./replication-plan \
  --model "$MODEL" --teacher-runs ./teacher-runs --control-runs ./control-runs \
  --output ./replication-runs
python "$EXP/teacher_context_replication.py" compare --freeze ./replication-plan \
  --runs ./replication-runs --output ./replication-comparison.json
python "$EXP/teacher_context_inspect.py" --freeze ./replication-plan \
  --runs ./replication-runs --tokenizer "$MODEL/tokenizer.json" \
  --curation "$CURATION_LAB" --output ./replication-inspect
```

## Reproduce

Prepare the input on Linux x86-64 with Python 3.11.15 and the
[Linux dependencies](requirements-linux.txt). The measured training and
evaluation ran on a single RTX 5070 Laptop GPU with Python 3.12.14 and
the [recorded CUDA and Python versions](versions-windows.txt).
The Windows entry calls the vendored SFT workflow directly with a
single CUDA device and BF16. The Linux ADE backend completed its first
optimizer step in 220 seconds in the isolated CPU VM. That diagnostic
was stopped before the full run. The reported adapters and metrics are
from the Windows CUDA workflow.

Use the pinned ADE checkout
`b231ade51bf43c66367db7210ab6ea182b24c342`, and
[Qwen2.5-0.5B-Instruct revision 7ae5576](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The model identity file records the SHA-256 of the full Safetensors file.
Use the original GSM8K train and test JSONL files and maintain LF for
their byte hashes.

```bash
EXP=experiments/ade-matched-llamafactory
ROLLOUTS=experiments/ade-trajectory-selection
python "$EXP/prepare.py" --ade "$ADE" --model "$MODEL" \
  --model-identity "$EXP/model-identity.json" --gsm8k "$GSM8K" \
  --rollouts "$ROLLOUTS/train-rollouts.jsonl" --collection "$ROLLOUTS/collection.json" \
  --decisions "$ROLLOUTS/piccolo-audit/trajectory-decisions.json" --output ./matched-packs

python "$EXP/piccolo_selection_audit.py" --model "$MODEL" \
  --receipt "$EXP/data-receipt.json" --rollouts "$ROLLOUTS/train-rollouts.jsonl" \
  --decisions "$ROLLOUTS/piccolo-audit/trajectory-decisions.json" --output ./selection-audit

for arm in random outcome trace_quality; do
  python "$EXP/train.py" --ade "$ADE" --model "$MODEL" --packs ./matched-packs \
    --arm "$arm" --seed 13 --epochs 1 --device cuda --revision "$(git -C "$ADE" rev-parse HEAD)" \
    --output "./matched-runs/$arm"
  python "$EXP/evaluate.py" --model "$MODEL" --packs ./matched-packs \
    --training "./matched-runs/$arm" --device cuda --output "./matched-runs/$arm/evaluation.json"
done
mkdir -p ./matched-runs/base
python "$EXP/evaluate.py" --model "$MODEL" --packs ./matched-packs \
  --device cuda --output ./matched-runs/base/evaluation.json
python "$EXP/analyze.py" ./matched-packs ./matched-runs ./matched-summary.json
```

Repeat the training and evaluation with seeds 27 and 41 in fresh output directories. The longer-cap follow-up uses the seed-13 adapters and adds `--max-new-tokens 256` to the evaluation command.
