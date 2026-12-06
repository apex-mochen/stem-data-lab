# Data-Juicer scene splitting timing

The standard standalone CLI processed three repository MP4s in three fresh processes per setting. Tests used Data-Juicer `66797faf55b76a1e1ac7531a303fbd65883c98c2`, Windows, Python 3.12.14, datasets 4.8.4, PySceneDetect 0.6.7, OpenCV 4.11.0 and FFmpeg 9.1. [Original report #756](https://github.com/datajuicer/data-juicer/issues/756)

| FFmpeg setting | End to end, median | Input videos/s, median | Scene detection, median | Five FFmpeg calls, median |
| --- | ---: | ---: | ---: | ---: |
| Operator default | 7.432 s | 0.404 | 0.773 s | 1.475 s |
| Add `-threads:v 1` | 12.672 s | 0.237 | 0.956 s | 6.623 s |

All six runs preserved the source order, detected frame boundaries, output counts of 3/1/2, and output stream properties including decoded frame counts. The original single-scene video passed through unchanged. The five re-encoded files differ in byte content between settings. In this workload most of the added wall time was inside FFmpeg. The reporting environment was Ubuntu and its FFmpeg build was unspecified. The reported log message did not appear during these runs. [Raw timings and file hashes](results.json)

Install Data-Juicer's runtime dependencies and PySceneDetect with an OpenCV backend. Put ffmpeg and ffprobe on PATH. Check out the revision above with its three `tests/ops/data/video[1-3].mp4` fixtures. Keep the two experiment scripts together because the timing hook loads inside the CLI's spawned worker.

    python replay.py DATA_JUICER_CHECKOUT FRESH_OUTPUT_DIR

The timed interval includes Python startup, detection, re-encoding and JSONL export. File checks with ffprobe run after each timed interval. The existing PR covers a separate FFmpeg failure propagation bug. [PR #1358](https://github.com/datajuicer/data-juicer/pull/1358)
