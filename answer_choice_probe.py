"""Probe GSM8K final-number preferences with reciprocal distractors and edited rationales."""

import argparse
import hashlib
import heapq
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from calculator_ablation import (
    EOS,
    FORMATS,
    NUMBER,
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

CONDITIONS = ("question", "rationale", "swapped")
LITERAL = re.compile(NUMBER)


def number(row):
    tokens, _, begin = document(row, "plain")
    return bytes(tokens[begin:-1]).decode()


def reciprocal_pairs(rows):
    """Pair distinct answers of identical printed shape, most frequent groups first."""
    groups = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        value = number(row)
        groups[re.sub("[0-9]", "#", value)][value].append(index)
    pairs = []
    for shape in sorted(groups):
        values = groups[shape]
        heap = [(-len(indices), value) for value, indices in values.items()]
        heapq.heapify(heap)
        while len(heap) >= 2:
            left, right = heapq.heappop(heap), heapq.heappop(heap)
            pairs.append((values[left[1]].pop(), values[right[1]].pop()))
            for size, value in (left, right):
                if size < -1:
                    heapq.heappush(heap, (size + 1, value))
    return pairs


def swap_literals(text, answer, foil):
    replacements = {answer: foil, foil: answer}
    return LITERAL.sub(lambda match: replacements.get(match[0], match[0]), text)


def prefixes(row, answer, foil):
    tokens, solution, final = document(row, "plain")
    question = tokens[:solution]
    delimiter = "\n#### "
    rationale = bytes(tokens[solution:final]).decode()
    assert rationale.endswith(delimiter)
    edited = swap_literals(rationale, answer, foil)
    return (question + list(delimiter.encode()), tokens[:final], question + list(edited.encode()))


def model_input(prefix, candidate, context):
    # Predict each answer byte and its terminal EOS from one shared prefix window.
    answer = list(candidate.encode())
    if len(answer) >= context:
        raise ValueError("candidate does not fit the context")
    kept = prefix[-(context - len(answer)) :]
    return kept + answer, len(kept) - 1, answer + [EOS]


@torch.inference_mode()
def log_probabilities(model, examples, batch_size, device):
    model.eval()
    scores = []
    for left in range(0, len(examples), batch_size):
        batch = examples[left : left + batch_size]
        width = max(len(ids) for ids, _, _ in batch)
        padded = [ids + [0] * (width - len(ids)) for ids, _, _ in batch]
        batch_idx, pos, labels = [], [], []
        for i, (_, start, expected) in enumerate(batch):
            batch_idx.extend([i] * len(expected))
            pos.extend(range(start, start + len(expected)))
            labels.extend(expected)
        logits = model(torch.tensor(padded, device=device))[batch_idx, pos]
        selected = logits.log_softmax(-1).gather(1, torch.tensor(labels, device=device)[:, None])
        chunks = selected.flatten().split([len(labels) for _, _, labels in batch])
        scores.extend(chunk.double().sum().item() for chunk in chunks)
    return scores


def evaluate_choice(margins, pair_positions):
    return {
        "correct": sum(delta > 0 for delta in margins),
        "ties": sum(delta == 0 for delta in margins),
        "pairs_preferring_same_value_on_both_questions": sum(
            margins[i] * margins[j] < 0 for i, j in pair_positions
        ),
        "mean_gold_minus_foil_log_probability": statistics.mean(margins),
    }


def last_mentioned(prefix, gold, foil):
    text = bytes(token for token in prefix if token < 256).decode(errors="replace")
    mentions = [value for value in LITERAL.findall(text) if value in (gold, foil)]
    return mentions[-1] if mentions else None


def run(args):
    if min(args.rows, args.threads, args.eval_batch) < 1:
        raise ValueError("row count, threads and evaluation batch size must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    test = read_split(args.data, "test")
    if args.rows > len(test):
        raise ValueError("requested more held-out rows than the official split")
    train, excluded = exclude_overlap(read_split(args.data, "train"), test)
    heldout = sorted(test, key=lambda r: hashlib.sha256(r["question"].encode()).digest())[
        : args.rows
    ]
    pairs = reciprocal_pairs(heldout)
    if not pairs:
        raise ValueError("no distinct same-shape answer pairs")
    context = 1024
    examples, questions = [], []
    for i, j in sorted(pairs + [(b, a) for a, b in pairs]):
        row = heldout[i]
        gold, foil = number(row), number(heldout[j])
        inputs = prefixes(row, gold, foil)
        retained = context - len(gold)
        copied = {
            mode: last_mentioned(prefix[-retained:], gold, foil)
            for mode, prefix in zip(CONDITIONS, inputs)
        }
        questions.append(
            {
                "row": i,
                "foil_row": j,
                "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                "gold": gold,
                "foil": foil,
                "edited_visible_bytes": sum(
                    a != b for a, b in zip(inputs[1][-retained:], inputs[2][-retained:])
                ),
                "rationale_prefix_truncated": len(inputs[1]) > retained,
                "last_mentioned_candidate": copied,
            }
        )
        for prefix in inputs:
            for candidate in (gold, foil):
                examples.append(model_input(prefix, candidate, context))
    docs = {style: [document(row, style)[0] for row in train] for style in FORMATS}
    positions = {q["row"]: pos for pos, q in enumerate(questions)}
    pair_positions = [(positions[a], positions[b]) for a, b in pairs]
    seeds = (17, 29, 43)
    reference = json.loads(
        Path(__file__).with_name("results").joinpath("context-ablation.json").read_text()
    )
    fingerprints = {
        (r["seed"], r["style"]): r for r in reference["runs"] if r["training_context"] == context
    }
    runs = []
    for index, seed in enumerate(seeds):
        for style in FORMATS if index % 2 == 0 else reversed(FORMATS):
            torch.manual_seed(seed)
            model = Decoder(context, fixed_positions=True)
            init = initial_weights(model)
            model.to(device)
            stream, _ = token_stream(docs[style], seed, 4096 * 256)
            stream_sha = hashlib.sha256(stream.numpy().astype("<u2").tobytes()).hexdigest()
            old = fingerprints[seed, style]
            if (init, stream_sha) != (
                old["initial_trainable_weights_sha256"],
                old["ordered_stream_u16le_sha256"],
            ):
                raise ValueError(
                    "model initialization or token stream differs from the context ablation"
                )
            fit(model, stream, 256, 4, context, device)
            scores = log_probabilities(model, examples, args.eval_batch, device)
            margins = {k: [] for k in CONDITIONS}
            for i in range(len(questions)):
                for k, condition in enumerate(CONDITIONS):
                    pos = 2 * (len(CONDITIONS) * i + k)
                    margins[condition].append(scores[pos] - scores[pos + 1])
            changes = [b - a for a, b in zip(margins["rationale"], margins["swapped"])]
            runs.append(
                {
                    "seed": seed,
                    "format": style,
                    "initial_weights_sha256": init,
                    "training_stream_sha256": stream_sha,
                    "choice": {k: evaluate_choice(v, pair_positions) for k, v in margins.items()},
                    "gold_to_foil_after_swap": sum(
                        a > 0 > b for a, b in zip(margins["rationale"], margins["swapped"])
                    ),
                    "foil_to_gold_after_swap": sum(
                        a < 0 < b for a, b in zip(margins["rationale"], margins["swapped"])
                    ),
                    "mean_swap_minus_original_margin": statistics.mean(changes),
                    "margins_in_question_order": margins,
                }
            )
    return {
        "source": {"revision": SOURCE, "split_sha256": SPLITS},
        "excluded_training_rows": excluded,
        "training": {
            "context": context,
            "targets_per_arm": 4096 * 256,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "training_rows": len(train),
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch": str(torch.__version__),
        },
        "heldout_rows": len(heldout),
        "paired_rows": len(questions),
        "reciprocal_pairs": len(pairs),
        "visible_swap_rows": sum(q["edited_visible_bytes"] > 0 for q in questions),
        "truncated_rationale_prefixes": sum(q["rationale_prefix_truncated"] for q in questions),
        "last_mentioned_baseline": {
            mode: {
                "correct": sum(q["last_mentioned_candidate"][mode] == q["gold"] for q in questions),
                "abstained": sum(q["last_mentioned_candidate"][mode] is None for q in questions),
            }
            for mode in CONDITIONS
        },
        "questions": questions,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-batch", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("results/answer-choice-probe.json"))
    args = parser.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
