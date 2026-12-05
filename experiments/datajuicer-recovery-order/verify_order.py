"""Verify readback order and retained-record lineage across fresh and resumed jobs."""

import argparse
import json
from pathlib import Path

from real_replay import data_digest


def read(directory, case, phase):
    return json.loads((directory / case / f"{phase}.json").read_bytes())


def compare(directory, clean_case, resumed_case):
    clean = read(directory, clean_case, "clean")
    resumed = read(directory, resumed_case, "resume")
    stopped = read(directory, resumed_case, "interrupt")
    assert clean["suffix_rows"] == resumed["suffix_rows"] == 2048
    assert clean["content_sha256"] == resumed["content_sha256"]
    assert clean["retained"].keys() == resumed["retained"].keys()
    assert len(stopped["commits"]) == resumed["reused_commits"] > 0
    difference = [
        {"article_id": int(article_id), "fresh_row_id": first, "resumed_row_id": resumed["retained"][article_id]}
        for article_id, first in clean["retained"].items()
        if first != resumed["retained"][article_id]
    ]
    prefix = None
    if clean["prefix_sha256"] is not None:
        assert clean["prefix_rows"] == resumed["prefix_rows"] == 4096
        prefix = {"fresh": clean["prefix_sha256"], "resumed": resumed["prefix_sha256"]}
    return {
        "ray_version": resumed["ray_version"], "reused_manifests": resumed["reused_commits"],
        "retained_articles": resumed["suffix_rows"], "article_content_sha256": resumed["content_sha256"],
        "prefix_order_sha256": prefix, "parquet_readback_order_matches": clean["ordered_sha256"] == resumed["ordered_sha256"],
        "retained_id_sha256": {"fresh": data_digest(clean["retained"]), "resumed": data_digest(resumed["retained"])},
        "changed_representative_count": len(difference), "changed_representatives": difference,
        "wall_seconds": {"fresh": clean["seconds"], "interrupted": stopped["seconds"], "resume": resumed["seconds"]},
    }


def check(directory):
    runs = {
        "two_halves_observed": ("order-clean", "order-resume"),
        "two_halves_ordered_observed": ("sorted-clean", "sorted-resume"),
        "repeated_anchors_observed": ("anchor-clean", "anchor-resume"),
        "repeated_anchors_cli": ("native-clean", "native-resume"),
        "repeated_anchors_ordered_cli": ("anchor-sort-clean", "anchor-sort-resume"),
    }
    evidence = {key: compare(directory, *cases) for key, cases in runs.items()}
    across_boundary = evidence["repeated_anchors_observed"]
    assert across_boundary["prefix_order_sha256"]["fresh"] != across_boundary["prefix_order_sha256"]["resumed"]
    assert across_boundary["changed_representative_count"] > 0
    assert evidence["repeated_anchors_cli"]["changed_representative_count"] > 0
    for key in ("two_halves_ordered_observed", "repeated_anchors_ordered_cli"):
        assert evidence[key]["changed_representative_count"] == 0
        assert evidence[key]["parquet_readback_order_matches"]
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.directory), indent=2, sort_keys=True))
