# Data-Juicer video motion frame access

The [motion filter change](https://github.com/apex-mochen/data-juicer/commit/7925ee39b74c00bf17ad97061427d68336fb3aa6)
stops when an FFmpeg seek lands before the requested frame. OpenCV can
report a successful seek while clamping the requested index to the end.
On the variable-timestamp fixture, requests for frames 585 and 650 both
returned position 556. The instrumented original stops the diagnostic
after observing that repeated position. The revised default CLI completes
and exports one row with motion score 0.6458544208.

The optional `prefer_sequential_decode` setting advances through short
forward gaps using OpenCV `grab()`. In the six repository videos at 2 fps,
seek calls drop from 212 to 4 and the complete optical-flow arrays match
per-video. The stronger variable-timestamp fixture changes the selected
frames with the option enabled at 2 and 30 fps. The default seek mode
matches the original seek-only reference with an end-of-video stop on both
variable-rate fixtures.

| Standalone JSONL-to-Parquet, median of three pairs | Main | Sequential option |
| --- | ---: | ---: |
| End-to-end elapsed | 11.228 s | 8.428 s |
| Input rows/s | 0.623 | 0.831 |
| Retained rows | 2 | 2 |

The standalone input is seven records over the same six real video files,
including one duplicate-video record. Both versions use 96×128 frames, a
sampling rate of 2 fps, and a motion score floor of 2. The two retained rows
match in scores, metadata, and output order on each pair. A single local
Ray 2.52.0 task-mode pair consumes 18 rows and retains the same six IDs
with identical content and order. The replay uses CPU optical flow on
Windows, Python 3.12.14, and OpenCV 4.10.0.

## Replay

Use Data-Juicer checkouts at `66797fa` and `7925ee3` with Python, OpenCV,
PyArrow, psutil, and the repository's video fixtures. To recreate the two
variable-rate inputs, run FFmpeg 9.1 with the original repository clips.

```sh
ffmpeg -i BASE/tests/ops/data/video1.mp4 \
  -vf "select='not(eq(mod(n,5),1)+eq(mod(n,5),2))'" -fps_mode vfr \
  -threads 1 -c:v libx264 -preset ultrafast -an variable-fps.mp4
ffmpeg -i BASE/tests/ops/data/video2.mp4 -vf "setpts=PTS+floor(N/48)*1/TB" \
  -fps_mode vfr -threads 1 -c:v libx264 -preset veryfast -g 48 -an variable-gap.mp4
python replay.py BASE CANDIDATE OUT --sizes 96x128 --thresholds 2 \
  --pairs 3 --fps 2 --prefer-sequential-decode
PYTHONPATH=CANDIDATE python differential.py variable-rate.json variable-fps.mp4 variable-gap.mp4
python guard_cli.py CANDIDATE variable-gap.mp4 GUARD_OUT
PYTHONPATH=BASE python ray_replay.py BASE/tests/ops/data BASE_OUT --mode task
PYTHONPATH=CANDIDATE python ray_replay.py BASE/tests/ops/data CANDIDATE_OUT \
  --mode task --prefer-sequential-decode
```

[Standalone receipts](standalone.json) · [Decoded-frame comparison](frames.json) ·
[Variable-rate comparison](variable-rate.json) · [Default CLI receipt](clamped-seek-cli.json)
