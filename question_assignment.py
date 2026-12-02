"""Measure question-conditioned answer assignment on a disjoint GSM8K test subset."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from answer_choice_probe import log_probabilities, model_input, number, reciprocal_pairs
from calculator_ablation import (
    BOS,
    FORMATS,
    SOURCE,
    SPLITS,
    Decoder,
    document,
    exclude_overlap,
    fit,
    read_split,
    token_stream,
)
from context_ablation import initial_weights


CONTEXT = 1024
SEEDS = (17, 29, 43)
MODES = ("original", "shuffled")
WORD = re.compile(r"[A-Za-z]+")
TOLERANCE = 1e-5  # nats, to avoid counting numerical ties as assignments


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def shuffle_words(text):
    """Permute ASCII word slots within equal-length groups, preserving digit positions."""
    groups = defaultdict(list)
    for word in WORD.findall(text):
        groups[len(word)].append(word)
    rng = random.Random(int(digest(text), 16))
    for length in sorted(groups):
        rng.shuffle(groups[length])
    return WORD.sub(lambda m: groups[len(m[0])].pop(), text)


def prompt(question):
    return [BOS, *f"Question: {question}\nSolution: \n#### ".encode()]


def examples_for_pairs(rows):
    examples, pairs = [], []
    changed = 0
    skipped = 0
    for left, right in reciprocal_pairs(rows):
        group = []
        details = []
        for i, j in ((left, right), (right, left)):
            question = rows[i]["question"]
            gold, foil = number(rows[i]), number(rows[j])
            original = prompt(question)
            shuffled = prompt(shuffle_words(question))
            if len(original) + len(gold.encode()) > CONTEXT:
                break
            group.extend(
                model_input(prefix, candidate, CONTEXT)
                for prefix in (original, shuffled)
                for candidate in (gold, foil)
            )
            details.append(
                {
                    "id": digest(question),
                    "answer": gold,
                    "changed": original != shuffled,
                }
            )
        if len(details) != 2:
            skipped += 1
            continue
        pairs.append(details)
        changed += sum(row["changed"] for row in details)
        examples.extend(group)
    return examples, pairs, changed, skipped


def credit(margins):
    return np.where(margins > TOLERANCE, 1.0, np.where(margins < -TOLERANCE, 0.0, 0.5))


def assignment(margins):
    """A fixed preference for either printed answer cancels across reciprocal questions."""
    return credit(np.asarray(margins, dtype=float).sum(axis=-1))


def interval(values, draws):
    values = np.asarray(values, dtype=float)
    bounds = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(values.mean()), "pair_bootstrap_95pct": bounds.tolist()}


def summary(runs, pair_count):
    # The same sampled pair is reused for every model, format and input condition.
    draws = np.random.default_rng(581).integers(pair_count, size=(5000, pair_count))
    by_format = {}
    result = {}
    for style in FORMATS:
        subset = [r for r in runs if r["format"] == style]
        by_format[style] = signals = {}
        for mode in MODES:
            signals[mode] = np.mean(
                [assignment(r["gold_minus_foil"][mode]) for r in subset], axis=0
            )
        result[style] = {
            **{mode: interval(signals[mode], draws) for mode in MODES},
            "original_minus_shuffled": interval(
                signals["original"] - signals["shuffled"], draws
            ),
        }
    result["plain_minus_annotated_on_original"] = interval(
        by_format["plain"]["original"] - by_format["annotated"]["original"], draws
    )
    return result


def run(data, device, eval_batch, rank_start=512, rank_stop=None):
    torch.set_num_threads(1)
    test = read_split(data, "test")
    clean, removed = exclude_overlap(read_split(data, "train"), test)
    ordered = sorted(test, key=lambda row: digest(row["question"]))
    rank_stop = len(ordered) if rank_stop is None else rank_stop
    if not 0 <= rank_start < rank_stop <= len(ordered):
        raise ValueError("invalid half-open range of test question hash ranks")
    heldout = ordered[rank_start:rank_stop]
    examples, pairs, changed, skipped = examples_for_pairs(heldout)
    if not pairs:
        raise ValueError("no eligible answer pairs")
    prior = Counter(number(row) for row in clean)
    # List the train-only baseline per pair, including ties. The same value wins
    # both questions whenever it has higher frequency, forcing an assignment tie.
    prior_scores = np.array([[prior[q["answer"]] for q in pair] for pair in pairs])
    prior_margins = np.log1p(prior_scores) - np.log1p(prior_scores[:, ::-1])
    docs = {style: [document(r, style)[0] for r in clean] for style in FORMATS}
    reference = json.loads(
        Path(__file__)
        .with_name("results")
        .joinpath("context-ablation.json")
        .read_text()
    )
    expected = {
        (r["seed"], r["style"]): r
        for r in reference["runs"]
        if r["training_context"] == CONTEXT
    }
    runs = []
    for n, seed in enumerate(SEEDS):
        for style in FORMATS if n % 2 == 0 else reversed(FORMATS):
            print(f"Training seed {seed}, {style}", flush=True)
            torch.manual_seed(seed)
            model = Decoder(CONTEXT, fixed_positions=True)
            initial = initial_weights(model)
            stream, _ = token_stream(docs[style], seed, 4096 * 256)
            stream_hash = hashlib.sha256(
                stream.numpy().astype("<u2").tobytes()
            ).hexdigest()
            old = expected[seed, style]
            if (initial, stream_hash) != (
                old["initial_trainable_weights_sha256"],
                old["ordered_stream_u16le_sha256"],
            ):
                raise RuntimeError("training fingerprint differs from the reference")
            model.to(device)
            fit(model, stream, 256, 4, CONTEXT, device)
            scores = np.array(
                log_probabilities(model, examples, eval_batch, device)
            ).reshape(len(pairs), 2, 2, 2)
            margins = scores[:, :, :, 0] - scores[:, :, :, 1]
            runs.append(
                {
                    "format": style,
                    "seed": seed,
                    "initial_weights_sha256": initial,
                    "stream_sha256": stream_hash,
                    "gold_minus_foil": {
                        mode: margins[:, :, i].tolist() for i, mode in enumerate(MODES)
                    },
                    "assignment_correct_tie_credit": {
                        mode: assignment(margins[:, :, i]).mean().item()
                        for i, mode in enumerate(MODES)
                    },
                    "ordinary_choice_tie_credit": {
                        mode: credit(margins[:, :, i]).mean().item()
                        for i, mode in enumerate(MODES)
                    },
                }
            )
    return {
        "split": {
            "source": SOURCE,
            "splits_sha256": SPLITS,
            "train_screened": len(clean),
            "excluded": removed,
            "evaluation_after_hash_rank": rank_start,
            "evaluation_before_hash_rank": rank_stop,
            "eligible_test_rows": len(heldout),
            "pairs": len(pairs),
            "over_context_pairs_excluded": skipped,
            "questions_changed_by_shuffle": changed,
        },
        "settings": {
            "training_targets": 1048576,
            "context": CONTEXT,
            "torch": str(torch.__version__),
            "device": str(device),
            "hardware": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
            ),
            "eval_batch": eval_batch,
            "assignment_tie_tolerance_nats": TOLERANCE,
            "bootstrap_seed": 581,
            "bootstrap_draws": 5000,
        },
        "pairs": pairs,
        "train_answer_prior": {
            "frequencies_per_pair": prior_scores.tolist(),
            "ordinary_choice_tie_credit": float(credit(prior_margins).mean()),
            "assignment_tie_credit": float(assignment(prior_margins).mean()),
            "pairs_with_equal_candidate_frequency": int(
                np.sum(prior_scores[:, 0] == prior_scores[:, 1])
            ),
        },
        "runs": runs,
        "paired_estimates": summary(runs, len(pairs)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--eval-batch", type=int, default=12)
    parser.add_argument("--rank-start", type=int, default=512)
    parser.add_argument("--rank-stop", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.eval_batch < 1:
        parser.error("--eval-batch must be positive")
    if args.output is None:
        if (args.rank_start, args.rank_stop) != (512, None):
            parser.error("specify --output for a custom subset of test questions")
        args.output = Path("results/question-assignment.json")
    result = run(args.data, torch.device(args.device), args.eval_batch, args.rank_start, args.rank_stop)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
