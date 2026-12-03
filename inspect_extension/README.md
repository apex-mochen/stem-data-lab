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
