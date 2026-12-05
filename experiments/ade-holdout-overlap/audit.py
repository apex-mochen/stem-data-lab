"""Verify text overlap between frozen ADE inputs and public benchmark prompts."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import unicodedata


PINNED_GSM8K_TEST = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
TOKEN = re.compile(r"\w+|[^\w\s]")
TRIGRAM_JACCARD = 0.82
TRIGRAM_CONTAINMENT = 0.90


def digest(content):
    return hashlib.sha256(content).hexdigest()


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return json.loads(path.read_bytes())


def training_rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["conversations"]):
            yield from batch.to_pylist()
    else:
        yield from load(path)


def normalized(text):
    return " ".join(TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()))


def user_turn(row):
    if "question" in row:
        return row["question"]
    return next(turn["value"] for turn in row["conversations"] if turn["from"] in {"human", "user"})


def trigrams(key):
    tokens = key.split()
    return set(zip(tokens, tokens[1:], tokens[2:]))


def literal_numbers(key):
    return Counter(re.findall(r"(?<!\w)\d+(?!\w)", key))


@dataclass(frozen=True)
class Question:
    key: str
    reference: str
    fixed_pack: bool = False


class OverlapIndex:
    def __init__(self, rows):
        self.rows = rows
        self.grams = [trigrams(row.key) for row in rows]
        self.exact = defaultdict(list)
        self.postings = defaultdict(list)
        for i, row in enumerate(rows):
            self.exact[row.key].append(i)
            for term in self.grams[i]:
                self.postings[term].append(i)

    def matches(self, key):
        grams = trigrams(key)
        counts = Counter(i for term in grams for i in self.postings.get(term, ()))
        exact = set(self.exact.get(key, ()))
        candidates = []
        for i in sorted(exact | counts.keys()):
            other = self.rows[i].key
            intersection = counts[i]
            total = len(grams) + len(self.grams[i]) - intersection
            shorter = min(len(grams), len(self.grams[i]))
            jaccard = intersection / total if total else 0.0
            containment = intersection / shorter if shorter else 0.0
            if i in exact:
                kind = "exact"
            elif shorter >= 8 and containment >= TRIGRAM_CONTAINMENT:
                small, large = sorted((key, other), key=len)
                kind = "embedded" if f" {small} " in f" {large} " else "approximate"
            elif shorter >= 4 and jaccard >= TRIGRAM_JACCARD:
                kind = "approximate"
            else:
                continue
            candidates.append({
                "train_id": self.rows[i].reference,
                "train_question_sha256": digest(other.encode()),
                "kind": kind,
                "jaccard": round(jaccard, 6),
                "containment": round(containment, 6),
                "same_numeric_literals": literal_numbers(key) == literal_numbers(other),
                "in_fixed_pack": self.rows[i].fixed_pack,
            })
        return candidates


def bind_open_thoughts(pool_path, selection_path, binding_path):
    pool = load(pool_path)
    selection = load(selection_path)
    binding = load(binding_path)
    assert fingerprint(pool_path) == binding["pool_sha256"]
    hashes = binding["packs"]["384"]["binding"]["input_sha256"]
    assert fingerprint(selection_path) == hashes["selection_ref"]
    assert len(pool) == 3840 and len(selection["selected_ids"]) == 384
    pack = []
    selected = set()
    for candidate in selection["selected_ids"]:
        assert re.fullmatch(r"openthoughts-\d+", candidate)
        index = int(candidate.split("-")[-1])
        assert index not in selected
        selected.add(index)
        pack.append({"conversations": pool[index]["conversations"]})
    candidate_pack = (json.dumps(pack, ensure_ascii=True, indent=2) + "\n").encode("utf-8")
    assert digest(candidate_pack) == hashes["data_ref"]
    questions = [Question(normalized(user_turn(row)), f"openthoughts-{i:04d}", i in selected)
                 for i, row in enumerate(pool)]
    return questions, {"rows": len(pool), "pack_rows": len(selected), "pool_sha256": binding["pool_sha256"],
                       "pack_sha256": hashes["data_ref"], "selection_sha256": hashes["selection_ref"]}


def benchmark_queries(data_dir, cohort_manifest, gsm8k_path):
    manifest = load(cohort_manifest)
    rows = defaultdict(list)
    for split, expected in manifest["dataset_sha256"].items():
        path = data_dir / f"{split}.json"
        assert expected == fingerprint(path), split
        for row in load(path):
            rows[f"processbench/{split}"].append((row["id"], normalized(row["problem"])))
    assert fingerprint(gsm8k_path) == PINNED_GSM8K_TEST
    for i, row in enumerate(load(gsm8k_path)):
        rows["gsm8k/test"].append((f"gsm8k-test:{i}", normalized(row["question"])))
    frozen = {item["id"]: (item["question_sha256"], item["partition"]) for item in manifest["rows"]}
    for records in rows.values():
        for iid, key in records:
            if iid in frozen:
                assert frozen[iid][0] == digest(key.encode())
    assert set(frozen) <= {iid for records in rows.values() for iid, _ in records}
    return rows, frozen


def add_gsm8k_panels(benchmarks, panels):
    gsm8k = [key for _, key in benchmarks["gsm8k/test"]]
    pins = {}
    for name, raw in panels:
        assert name not in benchmarks
        path = Path(raw)
        selected = []
        for row in load(path):
            key = normalized(row["question"])
            i = row["source_row"]
            assert type(i) is int and gsm8k[i] == key
            selected.append((f"gsm8k-test:{i}", key))
        assert len({iid for iid, _ in selected}) == len(selected)
        benchmarks[name] = selected
        pins[name] = fingerprint(path)
    return pins


def benchmark_overlap(benchmarks, frozen):
    grouped = {}
    for name, rows in benchmarks.items():
        grouped[name] = defaultdict(list)
        for iid, key in rows:
            grouped[name][key].append(iid)
    compared = {}
    for name, groups in sorted(grouped.items()):
        if not name.startswith("processbench/"):
            continue
        compared[name] = {}
        for other, other_groups in sorted(grouped.items()):
            if not other.startswith("gsm8k/"):
                continue
            same = sorted(groups.keys() & other_groups.keys())
            overlaps = [{"query_sha256": digest(key.encode()), "processbench_ids": sorted(groups[key]),
                         "gsm8k_ids": sorted(other_groups[key]),
                         "frozen_partitions": sorted({frozen[iid][1] for iid in groups[key] if iid in frozen})}
                        for key in same]
            compared[name][other] = {"exact_normalized_questions": len(overlaps),
                                     "frozen_questions": sum(bool(row["frozen_partitions"]) for row in overlaps),
                                     "matches": overlaps}
    return compared


def audit(training, benchmarks, frozen):
    index = OverlapIndex(training)
    result = {}
    for name, rows in benchmarks.items():
        keys = defaultdict(list)
        for iid, key in rows:
            keys[key].append(iid)
        stats = Counter()
        hits = []
        for key, ids in sorted(keys.items()):
            matches = index.matches(key)
            if not matches:
                continue
            tagged = [frozen[iid][1] for iid in ids if iid in frozen]
            kinds = {match["kind"] for match in matches}
            for kind in kinds:
                stats[kind] += 1
            stats["with_any_match"] += 1
            stats["frozen_questions_matched"] += bool(tagged)
            stats["fixed_pack_questions_matched"] += any(hit["in_fixed_pack"] for hit in matches)
            hits.append({"query_sha256": digest(key.encode()), "eval_ids": sorted(ids),
                         "frozen_partitions": sorted(set(tagged)), "matches": matches})
        result[name] = {"benchmark_rows": len(rows), "unique_prompts": len(keys),
                        "counts": dict(sorted(stats.items())), "hits": hits}
    return result


def controls(benchmarks):
    keys = sorted({key for rows in benchmarks.values() for _, key in rows
                   if len(trigrams(key)) >= 12 and re.search(r"\b\d+\b", key)},
                  key=lambda q: digest(q.encode()))[:64]
    results = Counter()
    for key in keys:
        wrapped = normalized("Solve the following math exercise and justify your calculation. ") + " " + key
        wrapped += " " + normalized("Give a final numeric result after checking any edge cases.")
        substituted = re.sub(r"\b\d+\b", "91763", key, count=1)
        for label, source in (("exact", key), ("wrapper", wrapped), ("number_edit", substituted)):
            matches = OverlapIndex([Question(source, "fixture")]).matches(key)
            for match in matches:
                results[f"{label}_{match['kind']}"] += 1
    assert results["exact_exact"] == results["wrapper_embedded"] == len(keys) == 64
    assert not (results["number_edit_exact"] or results["number_edit_embedded"])
    return {"groups": len(keys), "counts": dict(sorted(results.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "selection", "binding", "processbench", "cohort", "gsm8k", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--training-control", nargs=2, metavar=("NAME", "PATH"), action="append", default=[])
    parser.add_argument("--gsm8k-panel", nargs=2, metavar=("NAME", "PATH"), action="append", default=[])
    args = parser.parse_args()
    training, pins = bind_open_thoughts(args.pool, args.selection, args.binding)
    benchmarks, frozen = benchmark_queries(args.processbench, args.cohort, args.gsm8k)
    panel_hashes = add_gsm8k_panels(benchmarks, args.gsm8k_panel)
    suites = {"openthoughts-fixture": {"training": pins, "benchmarks": audit(training, benchmarks, frozen)}}
    for name, raw in args.training_control:
        assert name not in suites
        path = Path(raw)
        rows = [Question(normalized(user_turn(row)), str(row.get("id", f"{name}:{i}")))
                for i, row in enumerate(training_rows(path))]
        suites[name] = {"training": {"rows": len(rows), "sha256": fingerprint(path)},
                        "benchmarks": audit(rows, benchmarks, frozen)}
    receipt = {"cohort_sha256": fingerprint(args.cohort), "gsm8k_test_sha256": PINNED_GSM8K_TEST,
               "processbench_data_sha256": load(args.cohort)["dataset_sha256"],
               "gsm8k_panel_sha256": panel_hashes,
               "benchmark_overlap": benchmark_overlap(benchmarks, frozen),
               "thresholds": {"jaccard": TRIGRAM_JACCARD, "containment": TRIGRAM_CONTAINMENT},
               "controls": controls(benchmarks), "suites": suites}
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    for dataset, suite in suites.items():
        print(dataset, {bench: (r["unique_prompts"], r["counts"]) for bench, r in suite["benchmarks"].items()})
    print("benchmark overlaps", {
        name: {other: (entry["exact_normalized_questions"], entry["frozen_questions"])
               for other, entry in matrix.items()}
        for name, matrix in receipt["benchmark_overlap"].items()
    })


if __name__ == "__main__":
    main()
