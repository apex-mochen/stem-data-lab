"""Run the default FFmpeg seek path on a variable-timestamp clip."""

import argparse
import json
from pathlib import Path

from replay import file_digest, measure


def run(checkout, video, output):
    output.mkdir()
    source = output / "input.jsonl"
    source.write_text(json.dumps({
        "row_id": "gap", "text": "<__dj__video>", "videos": [video.as_posix()],
    }) + "\n", encoding="utf-8")
    receipt = measure(checkout, source, output / "cli", [16, 16], -1, False, 0.25)
    assert receipt["rows"] == 1
    receipt["input_sha256"] = file_digest(video)
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "video", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    run(**vars(parser.parse_args()))
