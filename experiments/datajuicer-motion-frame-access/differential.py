"""Check the exact optical-flow results while counting real backend calls."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from data_juicer.ops.filter import video_motion_score_filter as motion


class RepeatedClampedSeek(Exception):
    pass


class ObservedCapture:
    def __init__(self, capture, counts):
        self.capture = capture
        self.counts = counts

    def __getattr__(self, key):
        return getattr(self.capture, key)

    def read(self):
        self.counts["read"] += 1
        return self.capture.read()

    def grab(self):
        self.counts["grab"] += 1
        return self.capture.grab()

    def set(self, field, value):
        self.counts["seek"] += 1
        return self.capture.set(field, value)


def run(path, fps, original, stop_clamped=False, prefer_sequential_decode=False):
    capture = motion.VideoCapture
    counts = Counter()
    previous_clamp = None
    clamp_evidence = []

    @contextmanager
    def observe(*args, **kwargs):
        with capture(*args, **kwargs) as inner:
            yield ObservedCapture(inner, counts)

    def seek(cap, target, ffmpeg, prefer_sequential_decode):
        nonlocal previous_clamp
        cap.set(motion.cv2.CAP_PROP_POS_FRAMES, target)
        position = cap.get(motion.cv2.CAP_PROP_POS_FRAMES)
        if position < target:
            clamp_evidence.append({"target": target, "position": position})
            if stop_clamped:
                return False
            if position == previous_clamp:
                raise RepeatedClampedSeek
        previous_clamp = position if position < target else None
        # The original operator ignores the result of seek.
        return True

    with patch.object(motion, "VideoCapture", observe):
        op = motion.VideoMotionScoreFilter(
            sampling_fps=fps, size=(16, 16), if_output_optical_flow=True,
            prefer_sequential_decode=prefer_sequential_decode,
        )
        op.setup_model()
        with patch.object(motion, "_position_video_capture", seek if original else motion._position_video_capture):
            try:
                score, flows = op._compute_motion_scores_from_video(str(path))
            except RepeatedClampedSeek:
                return {"calls": dict(counts), "repeated_clamp": clamp_evidence}
    return {"calls": dict(counts), "score": float(score), "flow_count": len(flows),
            "flows_sha256": hashlib.sha256(np.asarray(flows).tobytes()).hexdigest()}


def main(paths, output, rates):
    motion.cv2.setNumThreads(1)
    rows = []
    for path in paths:
        for fps in rates:
            baseline = run(path, fps, True)
            candidate = run(path, fps, False, prefer_sequential_decode=True)
            default = run(path, fps, False)
            bounded = run(path, fps, True, stop_clamped=True) if "repeated_clamp" in baseline else baseline
            assert all(default[key] == bounded[key] for key in ("score", "flow_count", "flows_sha256"))
            matches = all(
                bounded[key] == candidate[key] for key in ("score", "flow_count", "flows_sha256")
            )
            row = {"video": path.name, "fps": fps, "matches": matches,
                   "baseline": baseline, "baseline_bounded": bounded, "default": default, "candidate": candidate}
            rows.append(row)
            print(path.name, fps, matches, baseline["calls"], candidate["calls"], flush=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--rates", type=float, nargs="+", default=(0.25, 2, 30))
    args = parser.parse_args()
    main(args.videos, args.output, args.rates)
