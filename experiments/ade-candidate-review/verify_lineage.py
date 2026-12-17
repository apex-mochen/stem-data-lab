"""Audit one-trajectory GSM8K selection lineage without exporting example text."""
import argparse
import json
from pathlib import Path
from train_reselection import ARMS, normalize_question, read, read_bound_pack, sha, verified, write


def indexed(path, key, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f"Source mismatch: {path.name}")
    records = {}
    for line_number, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        if row[key] in records:
            raise ValueError("Duplicate source ID")
        records[row[key]] = (line_number, row)
    return records


def verify_selection(selection, examples, inventory, source, quota):
    from ade.tasks.data_selection.ordered_rows import ordered_rows_sha256
    ids = selection["selected_ids"]
    if len(ids) != quota or len(set(ids)) != quota:
        raise ValueError("Invalid selection quota or repeated ID")
    # ADE sorts selected_groups by candidate ID; selected_ids orders trajectories.
    groups = selection["selected_groups"]
    if len(groups) != quota or selection["selection_size"] != quota:
        raise ValueError("Unexpected group count")
    by_trajectory = {}
    for group in groups:
        cid = group["candidate_id"]
        line, item = inventory[cid]
        if (len(item["trajectory_ids"]) != 1 or group["problem_id"] != item["problem_id"]
                or group["trajectory_ids"] != item["trajectory_ids"]):
            raise ValueError(f"Candidate group mismatch for {cid}")
        tid, = item["trajectory_ids"]
        if tid in by_trajectory:
            raise ValueError("Duplicate group trajectory")
        by_trajectory[tid] = cid, line
    if set(ids) != set(by_trajectory):
        raise ValueError("Selected trajectories differ from group membership")
    trace = []
    for pos, (tid, example) in enumerate(zip(ids, examples, strict=True)):
        cid, line = by_trajectory[tid]
        row_number, row = source[tid]
        if example != {k: v for k, v in row.items() if k not in {"trajectory_id", "target_contract"}}:
            raise ValueError(f"Training content mismatch at {pos}")
        trace.append(dict(position=pos, candidate_id=cid, trajectory_id=tid,
                          inventory_line=line, training_line=row_number))
    if ordered_rows_sha256(ids, examples) != selection["ordered_rows_sha256"]:
        raise ValueError("Ordered row digest mismatch")
    return trace


def audit(pool, pack, run):
    cohort = read(run / "cohort.json")
    receipt = read_bound_pack(pack / "results.json", cohort)
    verified(run / "pack-receipt.json", cohort["pack_receipt_sha256"])
    source = indexed(pool / "training-dataset.jsonl", "trajectory_id", receipt["pool_training_sha256"])
    inventory = indexed(pool / "candidate-inventory.jsonl", "candidate_id", receipt["pool_inventory_sha256"])
    questions = {normalize_question(r["question"]) for r in cohort["examples"]}
    if len(questions) != 96:
        raise ValueError("Invalid frozen holdout")
    for _, row in source.values():
        users = [m["value"] for m in row["conversations"] if m["from"] == "user"]
        if len(users) != 1 or normalize_question(users[0]) in questions:
            raise ValueError("Invalid prompt or exact holdout overlap")
    traces = {}
    for arm, side in ARMS.items():
        directory = pack / "objects" / arm
        refs = receipt["engine_objects_" + side]
        for name, key in (("dataset_info.json", "info_ref"), ("selection-result.json", "selection_ref"),
                          ("selected-examples.json", "data_ref")):
            verified(directory / name, refs[key])
        traces[arm] = verify_selection(read(directory / "selection-result.json"),
                                       read(directory / "selected-examples.json"),
                                       inventory, source, receipt[side]["rows"])
    swaps = [(a["position"], a["trajectory_id"], b["trajectory_id"])
             for a,b in zip(traces["original"],traces["reselected"],strict=True) if a != b]
    if swaps != [(r["position"],r["removed"],r["added"]) for r in receipt["replacements"]]:
        raise ValueError("Unreported selection change")
    return dict(source_rows=len(source), candidates=len(inventory), holdout=len(questions),
                normalized_exact_overlaps=0, swaps=swaps, traces=traces,
                pack_sha256=cohort["pack_receipt_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "pack", "run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.pool, args.pack, args.run)
    write(args.output, result)
    print({k:v for k,v in result.items() if k != "traces"})
