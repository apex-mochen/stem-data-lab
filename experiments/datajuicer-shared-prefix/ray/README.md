# Data-Juicer branch execution through Ray

This is a local rebase experiment for [Data-Juicer #916](https://github.com/datajuicer/data-juicer/pull/916) on `66797fa`. The patch registers the branch recipe, passes one ordered Arrow snapshot to the branches, preserves stage events and isolates generated caches between consumers. A separate small result reports completion of the common task without deserializing the dataset in the driver. Ray retries apply to individual branches, including when fail-fast is enabled. The worker cap limits submissions.

Before the snapshot change, a branch failed to reopen the common worker's temporary Arrow file on Ubuntu. A Windows Ray trial also failed when both branches concurrently tried to write the same cache file despite the recipe having disabled caching. Disabling implicit branch caching and giving each branch its own Dataset object let the shared snapshot be consumed without reusing a writer's temporary files.

## Results

The pipeline uses the same 8,192 CC-News articles as the [standalone replay](../). Ubuntu 24.04, Python 3.12, Ray 2.52.0 and datasets 4.8.4, with four CPU slots. Timings include recipe parsing and both Parquet exports. They exclude Ray startup and shutdown.

| Layout | Median of three complete sessions |
| --- | ---: |
| Independent Ray tasks, two prefix passes | 4.07 s |
| Ray common task, one prefix pass | 6.62 s |
| Driver common step, one prefix pass | 5.61 s |

Both outputs matched their independent controls by row ID, text and order in all 11 successful normal runs, including two additional local trials. Both Ray layouts executed the common step once. This lightweight shared prefix saved one computation but increased wall time. The experiment ran on one VM and did not measure throughput across physical nodes.

The standard CLI produced the same outputs. With an injected branch export failure, fail-fast retried the failed branch once and kept the queued sibling unstarted. Continue mode retried once and exported the unaffected sibling intact. Skip-export wrote neither output. A separate Ray task reconstructed four ordered Arrow rows, including a duplicate, from the snapshot after the source files were removed.

## Reproduce

Apply the patch in a clean checkout at `66797fa`. Follow the standalone replay to obtain the pinned `natural.parquet`. Then put the patched checkout on `PYTHONPATH` and use its normal dependencies, including Ray.

```sh
git apply /path/to/branch-ray-66797fa.patch
export PYTHONPATH="$PWD"
bash /path/to/ray/run.sh /path/to/natural.parquet /path/to/output
```

[Source patch](branch-ray-66797fa.patch) · [Receipts](receipts.json) · [Verified summary](report.json) · [CLI check](cli-check.json) · [Snapshot check](payload-check.json)
