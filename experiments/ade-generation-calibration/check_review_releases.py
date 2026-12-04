"""Replay staggered simulated returns against the published Piccolo panel."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

from review_panel import COHORTS, score, verified_panel, wire


def run(curation, audit, panel, output):
    sys.path.insert(0, str(curation))
    published_packet = panel / "blind-review.json"
    published_bytes = published_packet.read_bytes()
    packet, rows = verified_panel(audit, panel)
    assert wire(packet) == published_bytes
    development = [row["ordinal"] for row in rows if row["cohort"] == COHORTS[0]]
    heldout = [row["ordinal"] for row in rows if row["cohort"] == COHORTS[1]]
    assert (len(development), len(heldout)) == (12, 5)
    output.mkdir(parents=True, exist_ok=False)
    root = output / "versioned"
    command = [sys.executable, str(Path(__file__).with_name("review_releases.py")),
               "--curation", str(curation), "--audit", str(audit), "--panel", str(panel)]

    def execute(*args, root_dir=root, error=None):
        invocation = [*command, "--release", str(root_dir), *map(str, args)]
        result = subprocess.run(invocation, capture_output=True, encoding="utf-8")
        if error is not None:
            assert result.returncode != 0 and error in result.stderr, result.stderr
            return None
        if result.returncode:
            raise RuntimeError(result.stderr)
        return json.loads(result.stdout)

    def simulated(name, ordinals, labels):
        copy_packet = copy.deepcopy(packet)
        for ordinal, label in zip(ordinals, labels, strict=True):
            copy_packet["items"][ordinal]["verdict"] = label
        file = output / f"{name}.json"
        file.write_bytes(wire(copy_packet))
        return file

    dev_a = simulated("dev-a", development[:6], ["helpful", "unhelpful", "uncertain"] * 2)
    dev_b = simulated("dev-b", development[6:], ["unhelpful", "helpful", "helpful"] * 2)
    evaluation = simulated("heldout", heldout, ["helpful", "unhelpful", "uncertain", "helpful", "unhelpful"])
    alternate = simulated("heldout-alternate", heldout, ["unhelpful"] * 4 + ["uncertain"])
    binding = execute("bind")
    first = execute("publish", "--extend", binding["baseline_sha256"], dev_a)
    assert first["report"]["calibration"] is None and first["report"]["counts"]["pending"] == 11
    calibrated = execute("publish", "--extend", first["score_sha256"], dev_b)
    calibration = calibrated["report"]["calibration"]
    assert calibration["heldout"] is None and calibrated["report"]["counts"]["pending"] == 5

    manifest = root / "scores" / "manifest.json"
    before = manifest.read_bytes()
    execute("publish", "--extend", first["score_sha256"], evaluation, error="current release changed")
    edited = json.loads(evaluation.read_bytes())
    edited["items"][0]["question"] += " changed"
    changed = output / "changed.json"
    changed.write_bytes(wire(edited))
    execute("publish", "--extend", calibrated["score_sha256"], changed, error="review material changed")
    assert manifest.read_bytes() == before

    full = execute("publish", "--extend", calibrated["score_sha256"], evaluation)
    assert full["report"] == score(audit, panel, [dev_a, dev_b, evaluation])
    assert full["report"]["counts"]["pending"] == 0
    assert full["report"]["calibration"]["threshold"] == calibration["threshold"]
    assert execute("inspect", calibrated["score_sha256"]) == calibrated
    assert execute("inspect", first["score_sha256"]) == first
    assert execute("inspect", full["score_sha256"]) == full

    second_root = output / "alternate"
    assert execute("bind", root_dir=second_root) == binding
    alternate_full = execute("publish", "--extend", binding["baseline_sha256"], dev_b, dev_a, alternate,
                             root_dir=second_root)
    alternate_calibration = alternate_full["report"]["calibration"]
    assert alternate_calibration["threshold"] == calibration["threshold"]
    assert alternate_calibration["development"] == calibration["development"]
    assert alternate_calibration["heldout"] != full["report"]["calibration"]["heldout"]
    assert published_packet.read_bytes() == published_bytes

    return {**binding, "independent_verdicts": 0, "original_packet_retained": True,
            "development_rows": len(development), "heldout_rows": len(heldout),
            "verified_rows": full["verified_rows"], "partial_score_sha256": first["score_sha256"],
            "development_score_sha256": calibrated["score_sha256"], "final_score_sha256": full["score_sha256"],
            "alternate_heldout_score_sha256": alternate_full["score_sha256"],
            "matches_one_shot_score": True, "rejected_stale_and_edited_packets": True,
            "historical_reports_replayed": 3, "threshold_invariant_to_heldout_verdicts": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("curation", "audit", "panel", "output"):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    result = run(args.curation, args.audit, args.panel, args.output)
    (args.output / "receipt.json").write_bytes(wire(result))
    print(wire(result).decode("utf-8"), end="")
