# Replay independent filter predicates through Data-Juicer

Data-Juicer [PR #914](https://github.com/datajuicer/data-juicer/pull/914)
proposed explicit AND/OR composition. Its two child filters can cache results
under the same name even when reading different fields. The follow-up at
`7803fd88376ea2ff340b31369b77aac63eccad49` evaluates each child against the
original row with separate mutable statistics. Each child starts with the
row's existing stats. The combined operator records one final keep decision.

The replay uses the first 8,192 records of the pinned [CC-News shard](https://huggingface.co/datasets/vblagoje/cc_news/blob/81eb2ce0d2a9dad6ad16b68ef750ec290880fa36/plain_text/train-00000-of-00005.parquet).
It compares title length ≥70 and body length ≥750 against independent Python
predicates, then checks every exported ID, title, and body. The default CLI
retained 1,094 AND rows and 7,301 OR rows in source order with either operand
order. A two-CPU local Ray run produced the same records and field contents
after sorting the output by source ID. Ray wrote the files in a different
order from the source.

Run these commands from the Data-Juicer checkout at the candidate revision in
an environment with its CPU and Ray dependencies. Use a fresh directory for
each run.

```bash
python "$REPLAY" "$CC_NEWS_PARQUET" "$DEFAULT_OUTPUT" default
python "$REPLAY" "$CC_NEWS_PARQUET" "$RAY_OUTPUT" ray --one-order
```

The receipts capture Windows CPU runs with Python 3.12.14, Datasets 4.8.4, and Ray
2.52.0. Each wall time includes process startup, data loading, filtering, and
writing Parquet. This is a correctness comparison. The earlier implementation
selects different records on the regression fixture, so its time is not a
matched performance baseline. The replay exercises CPU filters.
