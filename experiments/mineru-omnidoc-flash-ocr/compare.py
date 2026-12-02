import hashlib
import json
from pathlib import Path
import statistics
import sys

WORKLOADS = {
    "mixed-18": ("warm-baseline", "mixed-a3", "lazy-18-b1", "lazy-18-b2"),
    "repeated-mixed-54": ("big-a1", "big-b1"),
}

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def metrics(work, tags):
    count = set()
    reports = []
    for tag in tags:
        run = work / "runs" / tag
        m = json.loads((run / "perf.json").read_text(encoding="utf-8"))
        count.add(m["n_pages"])
        m["input"] = Path(m["input"]).name
        reports.append(m | {"tag": tag})
    assert len(count) == 1
    outputs = {m["output_sha256"] for m in reports}
    return {
        "same_middle_json_bytes": len(outputs) == 1,
        "runs": reports,
        "median_by_arm": {
            mode: {
                k: statistics.median(m[k] for m in reports if m["mode"] == mode)
                for k in ("seconds", "pages_per_second", "peak_tree_rss_mib", "peak_tree_private_mib")
            } | {
                "ocr_det_s": statistics.median(
                    m["stages"]["pdf.ocr_detection"] for m in reports if m["mode"] == mode
                ),
            }
            for mode in ("baseline", "lazy")
        },
    }

def quality(work, base, candidate):
    result_dir = work / "omni" / "result"
    def read_file(tag, suffix):
        return json.loads((result_dir / f"{tag}-markdown_quick_match{suffix}").read_text(encoding="utf-8"))
    a = read_file(base, "_metric_result.json")
    b = read_file(candidate, "_metric_result.json")
    markdown = {}
    for tag in (base, candidate):
        folder = work / "runs" / tag / f"{tag}-markdown"
        markdown[tag] = {p.name: digest(p) for p in folder.glob("*.md")}
        assert len(markdown[tag]) == 18
    keys = ("text_block", "display_formula", "table", "reading_order")
    suffixes = [f"_{k}_{s}.json" for k in keys for s in ("per_page_edit", "result")]
    suffixes.append("_table_per_table_TEDS.json")
    return {
        "baseline_tag": base, "candidate_tag": candidate, "pages": len(markdown[base]),
        "same_page_markdown_bytes": markdown[base] == markdown[candidate],
        "same_stats": a == b,
        "match_and_page_report_equal": {s: read_file(base, s) == read_file(candidate, s) for s in suffixes},
        "aggregate": {k: {"baseline": a[k]["all"], "candidate": b[k]["all"]} for k in keys},
        "markdown_sha256": markdown,
    }

def main():
    work = Path(sys.argv[1])
    results = {}
    for name, tags in WORKLOADS.items():
        if all((work / "runs" / tag / "perf.json").is_file() for tag in tags):
            results[name] = metrics(work, tags)
    try:
        results["quality"] = quality(work, "warm-baseline", "lazy-18-b2")
    except FileNotFoundError:
        pass
    (work / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for workload, row in results.items():
        if workload != "quality":
            print(workload, row["same_middle_json_bytes"], row["median_by_arm"])
        else:
            print("quality", row["same_page_markdown_bytes"], row["same_stats"], row["match_and_page_report_equal"])

if __name__ == "__main__":
    main()
