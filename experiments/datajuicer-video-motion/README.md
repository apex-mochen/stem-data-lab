# Score-only video motion filter replay

Data-Juicer's Farneback filter emits motion scores by default. The baseline
still retains each dense flow array, stacks them, and converts the result to
nested Python lists. The candidate retains flows only when the caller enables
`if_output_optical_flow`. Both builds compute the same per-frame magnitudes
and apply the same filter.

The fixture has seven records drawn from six MP4s already tracked by
Data-Juicer, including a row with the same video twice. The replay loads the
JSONL, scores at 2 FPS and exports Parquet through the normal default executor.
Each configuration runs in fresh processes with one operator worker, a fresh
local cache, and OpenCV configured for one thread. Both builds read the same
files. The report records the SHA-256 of each input video and compares the
ordered Parquet records, including every exported score, after reducing local
video paths to filenames.

Run the replay with the Data-Juicer dependencies, including PyArrow, psutil,
and an OpenCV build with Farneback support. The two checkout paths should
point to baseline `66797faf55b76a1e1ac7531a303fbd65883c98c2` and candidate
`0452786ab1f198f412963b727e72540b1d6f6390`. Use a fresh output directory for
each invocation.

```bash
python replay.py "$BASELINE" "$CANDIDATE" all-scores --thresholds 0 --pairs 3
python replay.py "$BASELINE" "$CANDIDATE" filtered --sizes 360x640 --thresholds 3 --pairs 1
python replay.py "$BASELINE" "$CANDIDATE" optical-flow --sizes 32x32 --thresholds 0 --pairs 1 --emit-optical-flow
```

The opt-in fixture supplies a metadata object on each row. The existing
export path expects that object when it attaches the flow arrays.

The timer covers external CLI startup through successful exit after Parquet
export. On Windows the reported peak is the largest peak working set of a
process in the CLI tree, observed at 20 ms intervals. This includes the
single operator worker even when the Python launcher delegates to a child.
Other systems sample each process's current RSS. Results describe this
single-host CPU fixture.

Measured with Windows, Python 3.12.14, OpenCV 4.10.0, Datasets 4.8.4, and
PyArrow 26.0.1. Each row summarizes three alternating baseline/candidate
pairs at the configured `size`. All 18 exports keep all seven records and
have matching ordered scores and output digests for the corresponding size.

| Configured size | Baseline peak MiB | Candidate peak MiB | Baseline CLI seconds | Candidate CLI seconds | Input records/s change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 × 128 | 393.40 | 337.64 | 13.897 | 13.046 | +6.5% |
| 180 × 320 | 1,123.85 | 338.74 | 17.718 | 15.685 | +13.0% |
| 360 × 640 | 3,905.74 | 349.85 | 28.701 | 20.863 | +37.6% |

[Per-run metrics, ordered scores, and fixture hashes](results.json)

With a minimum motion score of 3 at the largest setting, both builds retained
exactly four rows in the same order with the same scores. Peak working set
was 3,906.41 → 349.32 MiB and CLI time was 28.013 → 20.789 seconds in this
one paired replay.

[Filter threshold control](filtered-results.json)

With optical flow explicitly enabled and a 32 × 32 setting, both builds
exported seven rows, including the metadata arrays. Their complete ordered
record digests matched. The focused regression fails on the baseline for
both video-path and frame-field inputs and passes on the candidate.

[Opt-in export control](optical-flow-results.json)
