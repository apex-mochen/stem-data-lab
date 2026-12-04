"""Publish versioned scores from the original frozen Piccolo review packets."""

import argparse
import json
from pathlib import Path
import sys

from review_panel import read_verdicts, summarize, verified_panel, wire


FORMAT = "piccolo-review-score-binding-v1"


def bind(audit, panel, output):
    from curation_lab.release import ReleaseReader, ReleaseWriter
    from curation_lab.review import _line

    packet, _ = verified_panel(audit, panel)
    original = packet["snapshot_sha256"]
    output.mkdir(parents=True, exist_ok=False)
    with ReleaseReader(panel / "review-release", snapshot_sha256=original) as reader:
        provenance = {**reader.provenance, "piccolo_panel_sha256": original}
        assignments = list(reader)
    with ReleaseWriter(output / "scores", 8, {"purpose": "evaluation-only", "piccolo_panel_sha256": original},
                       activate=False) as baseline:
        for raw in assignments:
            baseline.write(_line(json.loads(raw)["record"]))
    with ReleaseWriter(output / "review", 8, {**provenance, "baseline_sha256": baseline.manifest_sha256}) as queue:
        for raw in assignments:
            queue.write(raw.decode("utf-8"))
    binding = {"format": FORMAT, "piccolo_panel_sha256": original,
               "baseline_sha256": baseline.manifest_sha256, "queue_sha256": queue.manifest_sha256}
    (output / "binding.json").write_bytes(wire(binding))
    return binding


def load_binding(output, panel, packet):
    from curation_lab.release import ReleaseReader

    binding = json.loads((output / "binding.json").read_bytes())
    original = packet["snapshot_sha256"]
    if binding.get("format") != FORMAT or binding.get("piccolo_panel_sha256") != original:
        raise ValueError("Score binding is for another blind panel")
    with ReleaseReader(panel / "review-release", snapshot_sha256=original) as reference:
        with ReleaseReader(output / "review", snapshot_sha256=binding["queue_sha256"]) as derived:
            provenance = {**reference.provenance, "piccolo_panel_sha256": original,
                          "baseline_sha256": binding["baseline_sha256"]}
            if derived.provenance != provenance or list(derived) != list(reference):
                raise ValueError("Bound queue differs from the original assignments")
    return binding


def inspect_release(output, binding, rows, digest):
    from curation_lab.release import ReleaseReader
    from curation_lab.trajectory_review import verify_trajectory_repair

    scores = output / "scores"
    verified = verify_trajectory_repair(scores, queue=output / "review", queue_sha256=binding["queue_sha256"],
                                        baseline_sha256=binding["baseline_sha256"], repaired_sha256=digest)
    with ReleaseReader(scores, snapshot_sha256=digest) as reader:
        scored = []
        for row, raw in zip(rows, reader, strict=True):
            versioned = json.loads(raw)
            verdict = versioned["effective_label"] if "review" in versioned else None
            scored.append({**row, "verdict": verdict})
    return {"score_sha256": digest, "verified_rows": verified["verified_rows"],
            "report": summarize(binding["piccolo_panel_sha256"], scored, verified["review_counts"])}


def publish(audit, panel, output, returns, extends):
    from curation_lab.trajectory_review import apply_trajectory_reviews

    packet, rows = verified_panel(audit, panel)
    binding = load_binding(output, panel, packet)
    original = read_verdicts(packet, returns)
    if not original:
        raise ValueError("No completed verdicts to publish")
    # The derived queue has identical assignment bytes. Only its manifest identity changes.
    decisions = [{**decision, "snapshot_sha256": binding["queue_sha256"]} for decision in original]
    after, _ = apply_trajectory_reviews(output / "scores", decisions, queue=output / "review",
                                       queue_sha256=binding["queue_sha256"], baseline_sha256=binding["baseline_sha256"],
                                       extends_sha256=extends)
    return inspect_release(output, binding, rows, after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curation", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bind", help="derive a scored release from the published panel")
    release = commands.add_parser("publish", help="merge completed review packets into a pinned score release")
    release.add_argument("--extend", required=True, help="baseline or current repaired score digest")
    release.add_argument("returns", nargs="+", type=Path)
    inspector = commands.add_parser("inspect", help="verify and score a historical repair by digest")
    inspector.add_argument("score_sha256")
    args = parser.parse_args()
    sys.path.insert(0, str(args.curation.resolve()))
    if args.command == "bind":
        result = bind(args.audit, args.panel, args.release)
    elif args.command == "publish":
        result = publish(args.audit, args.panel, args.release, args.returns, args.extend)
    else:
        packet, rows = verified_panel(args.audit, args.panel)
        result = inspect_release(args.release, load_binding(args.release, args.panel, packet), rows, args.score_sha256)
    print(wire(result).decode("utf-8"), end="")


if __name__ == "__main__":
    main()
