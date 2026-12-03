"""Measure the effect of corrected calculator labels with a matched swap control."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys

import torch

from compare import CONTEXT, EVAL_COUNT, SEEDS, SELECT_SIZE, counts, json_bytes
from compare import load_pool, rank_policies, select_with_ade, sha, source_row, train, training_batches

from calculator_ablation import evaluate, evaluation_windows, greedy_check

POLICIES = ("heuristic", "reviewed", "matched_swap")


def load_corrected_ids(curation, review_dir, pool, rollouts_digest):
    sys.path.insert(0, str(curation.resolve()))
    from curation_lab.release import ReleaseReader, verify_release

    receipt = json.loads((review_dir / "review-repair.json").read_bytes())
    if receipt["rollout_pool_sha256"] != rollouts_digest:
        raise ValueError("review belongs to a different rollout pool")
    packet = (review_dir / "review-packet.json").read_bytes().replace(b"\r\n", b"\n")
    if sha(packet) != receipt["review_packet_sha256"]:
        raise ValueError("review packet does not match its receipt")
    snapshot = review_dir / "scores"
    by_id = {case["id"]: case for case in pool}
    versions = []
    for name in ("before", "repaired"):
        version = receipt[name]
        verify_release(snapshot, snapshot_sha256=version)
        with ReleaseReader(snapshot, snapshot_sha256=version) as reader:
            origin = reader.provenance
            if (
                origin["purpose"] != "training-trajectory-quality-audit"
                or origin["source_rollouts_sha256"] != rollouts_digest
                or origin["review_packet_sha256"] != receipt["review_packet_sha256"]
                or (name == "repaired" and origin["baseline_sha256"] != receipt["before"])
            ):
                raise ValueError("review snapshot provenance does not match its receipt")
            rows = [json.loads(line) for line in reader]
        for row in rows:
            case = by_id[row["source_id"]]
            if row["source_row"] != case["source_row"] or row["rollout_sha256"] != sha(json_bytes(case)):
                raise ValueError("reviewed item does not resolve to its frozen rollout")
        versions.append(rows)
    changed = []
    for before, after in zip(*versions, strict=True):
        if before == after:
            continue
        expected = {**before, "effective_label": "unhelpful"}
        if not before["review_id"] or before["effective_label"] != "helpful" or after != expected:
            raise ValueError("unexpected edit in the corrected score release")
        changed.append(after)
    if [row["id"] for row in changed] != receipt["modified_step_ids"]:
        raise ValueError("corrected steps differ from the receipt")
    return {row["source_id"] for row in changed}, receipt


def arms(pool, rejected):
    ranked = rank_policies(pool)["trace_quality"]
    baseline = ranked[:SELECT_SIZE]
    removed = [i for i in baseline if pool[i]["id"] in rejected]
    if not removed:
        raise ValueError("the selected set contains no corrected examples")

    def response_bytes(i):
        return len(source_row(pool[i])["conversations"][1]["value"].encode())

    def stratum(i):
        case = pool[i]
        steps = counts(case)
        return (case["correct"], tuple(sorted(steps.items())))

    # Replace with the next nonrejected example in the same answer-outcome stratum.
    # The same rows fill both interventions, isolating which original rows leave.
    fallback = []
    for i in removed:
        j = next(
            j for j in ranked[SELECT_SIZE:]
            if pool[j]["correct"] == pool[i]["correct"]
            and pool[j]["id"] not in rejected and j not in fallback
        )
        fallback.append(j)
    strata = sorted(stratum(i) for i in removed)
    target_bytes = sum(response_bytes(i) for i in removed)
    candidates = [i for i in baseline if pool[i]["id"] not in rejected]
    eligible = [i for i in candidates if stratum(i) in strata]
    controls = [
        subset for subset in combinations(eligible, len(removed))
        if sorted(stratum(i) for i in subset) == strata
    ]
    if not controls:
        raise ValueError("could not match the outcome and step counts of the removed rows")
    matched = min(controls, key=lambda subset: abs(sum(response_bytes(i) for i in subset) - target_bytes))

    def ordered(taken):
        selected = [i for i in baseline if i not in taken] + fallback
        return selected + [i for i in ranked if i not in selected]

    rankings = {"heuristic": ranked, "reviewed": ordered(removed), "matched_swap": ordered(matched)}
    trace = {
        "reviewed_removed": [pool[i]["id"] for i in removed],
        "matched_removed": [pool[i]["id"] for i in matched],
        "common_replacements": [pool[i]["id"] for i in fallback],
        "reviewed_removed_response_bytes": target_bytes,
        "matched_removed_response_bytes": sum(response_bytes(i) for i in matched),
        "eligible_matched_swaps": len(controls),
    }
    return rankings, trace


def answer_supervision(docs, seed):
    marker = b"\n#### "
    spans = []
    for seq, _ in docs:
        # Label position p predicts original token p + 1. Skip BOS and final EOS.
        delimiter_end = bytes(seq[1:-1]).rindex(marker) + len(marker)
        spans.append((delimiter_end, len(seq) - 2))
    return sum(
        sum(label != -100 for label in labels[slice(*spans[row])])
        for batch in training_batches(docs, seed)
        for row, _, labels in batch
    )


def evaluate_arms(args, docs, rows):
    torch.set_num_threads(args.threads)
    windows = evaluation_windows(rows, "plain", CONTEXT)
    device = torch.device("cpu")
    scores = {policy: [] for policy in POLICIES}
    for index, seed in enumerate(SEEDS):
        init_hashes = set()
        for policy in POLICIES[index:] + POLICIES[:index]:
            model, receipt = train(docs[policy], seed)
            init_hashes.add(receipt["initial_weights_sha256"])
            measures = evaluate(model, windows, 8, device)
            generation = greedy_check(
                model, rows[:32], CONTEXT, 8, device, with_work=False, limit=128,
            )
            scores[policy].append({
                **receipt,
                "supervised_final_answer_bytes": answer_supervision(docs[policy], seed),
                "heldout": measures,
                "question_only": generation,
            })
            print(policy, seed, measures["final_number"]["nll"], generation["exact_correct"], flush=True)
        if len(init_hashes) != 1:
            raise ValueError("trained arms used different initial weights")
    return scores


def run(args):
    pool, test, digest = load_pool(args.data, args.rollouts)
    rejected, review = load_corrected_ids(args.curation, args.review, pool, digest)
    rankings, trace = arms(pool, rejected)
    scratch = args.output / "materialization"
    scratch.mkdir(parents=True)
    docs, selections = select_with_ade(args.ade, scratch, pool, args.output, rankings)
    old_run = json.loads(args.baseline.read_bytes())
    old_artifact = old_run["selections"]["trace_quality"]["selected_artifact_sha256"]
    assert selections["heuristic"]["selected_artifact_sha256"] == old_artifact
    assert len({arm["source_pool_sha256"] for arm in selections.values()}) == 1
    assert len({arm["correct_finals"] for arm in selections.values()}) == 1
    assert not set(selections["reviewed"]["source_ids"]) & rejected

    # Use the next 128 hashes after the previous ADE study's evaluation questions.
    heldout = sorted(test, key=lambda row: sha(row["question"].encode()))
    assert sha(json_bytes([row["question"] for row in heldout[:EVAL_COUNT]])) == old_run["heldout_questions_sha256"]
    rows = heldout[EVAL_COUNT:2 * EVAL_COUNT]
    assert not {case["question"] for case in pool} & {row["question"] for row in rows}
    scores = evaluate_arms(args, docs, rows)

    effect = {}
    for arm in ("heuristic", "matched_swap"):
        comparisons = {}
        for name in ("final_number", "solution"):
            paired = [
                t["heldout"][name]["nll"] - c["heldout"][name]["nll"]
                for t, c in zip(scores["reviewed"], scores[arm], strict=True)
            ]
            comparisons[name] = {"paired": paired, "mean": statistics.mean(paired)}
        effect[f"reviewed_minus_{arm}"] = comparisons
    receipt = {
        "rollouts_sha256": digest,
        "heldout_questions_sha256": sha(json_bytes([row["question"] for row in rows])),
        "heldout_count": len(rows),
        "review_baseline_sha256": review["before"],
        "repaired_review_sha256": review["repaired"],
        "review_packet_sha256": review["review_packet_sha256"],
        "reviewer": review["reviewer"],
        "swap": trace,
        "selections": selections,
        "runs": scores,
        "effect": effect,
    }
    (args.output / "reviewed-selection.json").write_bytes(json_bytes(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("ade", type=Path)
    parser.add_argument("curation", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=6)
    run(parser.parse_args())
