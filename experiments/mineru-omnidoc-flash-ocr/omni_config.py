import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("work", type=Path)
p.add_argument("tag")
a = p.parse_args()
dest = a.work / "runs" / a.tag
pred = dest / f"{a.tag}-markdown"
assert len(list(pred.glob("*.md"))) == 18
metrics = {
    "text_block": {"metric": ["Edit_dist"]},
    "display_formula": {"metric": ["Edit_dist"]},
    "table": {"metric": ["TEDS", "Edit_dist"], "teds_workers": 2},
    "reading_order": {"metric": ["Edit_dist"]},
}
config = {
    "end2end_eval": {
        "metrics": metrics,
        "dataset": {
            "dataset_name": "end2end_dataset",
            "ground_truth": {"data_path": str(a.work / "ground-truth.json")},
            "prediction": {"data_path": str(pred)},
            "match_method": "quick_match",
            "match_workers": 2,
        },
    },
}
(dest / "omni-config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
