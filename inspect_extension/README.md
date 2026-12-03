# STEM Trajectory for Inspect

This installable Inspect extension audits tool-call traces. It reports the fractions
of calls with an observed result, a recorded error, or a repeated successful
function, argument and result tuple. Each score includes call IDs and the zero-based
assistant and tool-result message indices for drill-down. Missing results and
ambiguous IDs have distinct statuses. Samples without calls are unscored.

Requires Python 3.11+ and Inspect AI 0.3.292+. Install from the repository root.

~~~bash
python -m pip install ./inspect_extension
inspect score path/to/run.eval --scorer stem_trajectory/tool_trajectory --action append
~~~

To restrict assignment and reporting to one tool, add `-S tool=calculator`.
Rates are per-sample fractions over observed calls and mean metrics aggregate
those sample fractions. Repeat rate measures a transcript pattern. Review the
problem and the preceding steps to judge whether a repeated action was useful.

The [rollout experiment](../README.md#real-model-rollouts-and-blind-step-review)
records a GSM8K example with real model output and a reproducible offline re-score.

## Audit native tool execution events

Use the execution scorer on logs that contain `ToolEvent` records.

~~~bash
inspect score path/to/run.eval --scorer stem_trajectory/tool_execution_trajectory --action append -S tool=calculator
~~~

This scorer reports completion, error, repeat and retry rates over recorded
executions. Every row carries the event UUID and call ID, plus the proposal and
result message IDs when Inspect recorded them. An execution with no reliable
completion timestamp is unresolved. Scorer-generated tool work is excluded.

A same-argument call is linked to a retry when the latest earlier execution of
that tool in the same span and server finished with an error before the call
began. Parallel calls and ties in the latest completion time leave the link
unset. A repeat requires the same successful result from an earlier completed
call. Truncated results cannot establish an exact repeat. The links describe
observed timing and inputs. Use the original message scorer for imported
transcripts without execution events, and look at case context to assess the
value of repeated work.

~~~bash
python inspect_extension/replay_tool_executions.py results/gsm8k-tool-rollouts/rollouts.jsonl runs/inspect-executions
~~~

The [recorded replay](../results/gsm8k-tool-rollouts/inspect-execution-replay.json)
starts from the same 20 frozen Qwen2.5 trajectories. Native Inspect execution
recreated all 21 recorded calculator results. Sending the proposals to the
scorer without their result messages yielded zero observed result messages,
while the persisted event log retained all 21 execution outcomes. A second arm
injected one failure before the first calculator action in each of five cases
and ran the same action again. The scorer linked all five failures to their
retries. The frozen cases still had two correct final answers. Each arm saved
and reloaded the log and reproduced all execution scores and references with
zero additional model tokens on both tested Inspect versions.
The installed 0.2.0 wheel also reproduced all 20 scores and their metadata
through the documented CLI on Inspect 0.3.292.

## Preserve Inspect tool lineage during Data-Juicer normalization

The native Inspect replay keeps calculator executions as tool events. Its
final messages contain the proposals but no tool results. The export below
uses each scored event UUID and proposal message ID to recover the result
at its original proposal. Data-Juicer then emits source positions for the
normalized turn. The audit checks that each proposal and its result share
a turn and that a retry links to the earlier failed event in that turn.

Use the published rollout JSONL to regenerate both logs with
"replay_tool_executions.py". Then run the export in the Inspect
environment and the audit in the
[pinned combined Data-Juicer checkout](https://github.com/apex-mochen/data-juicer/tree/cddfa5750304dd1cdf8c13307e7f22408d3054c5).

~~~bash
python replay_datajuicer_lineage.py export control.eval injected-retry.eval mapped-input.json
python replay_datajuicer_lineage.py audit mapped-input.json audited.json --workers 2
~~~

Use fresh output paths for each replay. The same 20 real GSM8K trajectories
were replayed under the control and injected-retry conditions. The combined
checkout retained all 47 tool execution links, including five injected
failures and their corresponding retries. Two empty conversations tested
Arrow schema handling. One- and two-worker outputs produced byte-identical
receipts containing the normalized text and history digests, source
positions and event IDs. This audit uses text-only calculator traces.
[Replay receipt](../results/gsm8k-tool-rollouts/inspect-datajuicer-lineage.json)
