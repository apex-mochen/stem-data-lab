# Read video durations from S3 ranges

Data-Juicer's Ray executor reads a Parquet manifest, filters on text, checks
video durations with PyAV, then writes selected rows back to S3. The
reference recipe stages each surviving video with
`s3_download_file_mapper`. The candidate opens a seekable S3 file directly
from `video_duration_filter` and preserves the original video URI.

Both recipes use the same eight repository MP4s. The text filter excludes
one clip before either recipe reads video data. The duration threshold
keeps the same four IDs in the same order, with identical duration
values. The keep-all control reads back the duration for all seven clips.

| Metric per complete Ray CLI session | Whole-object staging | S3 range reads |
| --- | ---: | ---: |
| Video GET response body bytes | 21,764,210 | 814,441 |
| Video GET requests | 7 × 200 | 23 × 206 |
| Local staged video bytes | 21,764,210 | 0 |
| Median wall time, seconds | 13.44 | 12.81 |

Three counterbalanced comparisons used Windows, Python 3.12, Ray 2.52.0,
PyArrow 26.0.1, and PyAV 13.1.0. The S3-compatible endpoint was Moto on
loopback. The byte totals measure successful video GET response bodies
and exclude manifest I/O, export I/O, HEAD responses, and HTTP headers.
The wall time includes Ray startup, input processing, and export. Request
count and latency can matter more on a remote service than on loopback.

[Filter comparison](results.json) · [Keep-all control](keep-all.json)

## Reproduce

Use the parent revision `66797fa` and the candidate in the source PR.
The [candidate code](https://github.com/apex-mochen/data-juicer/commit/a63f890ce4a59e1fc9a33bc13bf621b02d155995)
adds the range path to the PyAV backend. Nine duration tests passed with
PyAV and FFmpeg available.
Use the Data-Juicer environment with PyAV and Ray, and install the
`moto[server]` and `boto3` benchmark dependencies. Run the benchmark
with fresh output directories. It serves public repository clips on a
loopback S3 endpoint with test credentials.

```bash
python bench.py "$PARENT" "$CANDIDATE" ./filter-comparison
python bench.py "$PARENT" "$CANDIDATE" ./keep-all --rounds 1 --keep-all
```
