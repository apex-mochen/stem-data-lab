"""Cross GSM8K solution format with training and evaluation context at fixed token cost."""

import argparse
import hashlib
import json
import platform
import statistics
from pathlib import Path

import torch

from calculator_ablation import (
    FORMATS,
    SOURCE,
    SPLITS,
    Decoder,
    document,
    evaluate,
    evaluation_windows,
    exclude_overlap,
    fit,
    greedy_check,
    read_split,
    token_stream,
)


def initial_weights(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().numpy().astype("<f4").tobytes())
    return digest.hexdigest()


def prompt_coverage(rows, context, decode_limit):
    starts = [document(row, "plain")[1] for row in rows]
    return {
        "questions": len(rows),
        "full_prompt_at_first_prediction": sum(n <= context for n in starts),
        "full_prompt_through_decode_limit": sum(n + decode_limit - 1 <= context for n in starts),
        "maximum_initial_prompt_tokens": max(starts),
    }


def format_effects(runs, contexts, seeds):
    paired = {(r["training_context"], r["seed"], r["style"]): r for r in runs}
    comparisons = []
    for train_context in contexts:
        for eval_context in contexts:
            effects = {}
            for style in FORMATS:
                effects[style] = {}
                for metric in ("solution", "final_number"):
                    deltas = []
                    for seed in seeds:
                        scores = [
                            paired[train_context, seed, arm]["evaluation_by_context"][eval_context][
                                "teacher_forced"
                            ][style][metric]["nll"]
                            for arm in FORMATS
                        ]
                        deltas.append(scores[1] - scores[0])
                    effects[style][metric] = {"per_seed": deltas, "mean": statistics.mean(deltas)}
            comparisons.append(
                {
                    "training_context": train_context,
                    "evaluation_context": eval_context,
                    "plain_training_minus_annotated_training_nll": effects,
                }
            )
    return comparisons


def context_report(args):
    if (
        args.short < 2
        or args.long <= args.short
        or args.short % 2
        or args.long % 2
        or args.tokens_per_step % args.short
        or args.tokens_per_step % args.long
        or min(args.tokens_per_step, args.steps, args.eval_batch, args.threads) < 1
    ):
        raise ValueError("use two increasing even contexts dividing a positive per-update budget")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        raise ValueError("supply distinct training seeds")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    train = read_split(args.data, "train")
    test = read_split(args.data, "test")
    if not 1 <= args.greedy_rows <= args.eval_rows <= len(test):
        raise ValueError("generation must use a nonempty subset of available evaluation questions")
    train, removed = exclude_overlap(train, test)
    held_out = sorted(test, key=lambda row: hashlib.sha256(row["question"].encode()).digest())[
        : args.eval_rows
    ]
    greedy_rows = held_out[: args.greedy_rows]
    contexts = (args.short, args.long)
    docs = {style: [document(row, style)[0] for row in train] for style in FORMATS}
    windows = {
        c: {style: evaluation_windows(held_out, style, c) for style in FORMATS} for c in contexts
    }
    # Both windows must score exactly the same held-out bytes in the same order.
    denominators = {}
    for style in FORMATS:
        reference = None
        for c in contexts:
            _, targets, groups = windows[c][style]
            scored = targets[groups > 0]
            numbers = targets[groups == 2]
            if reference is None:
                reference = (scored, numbers)
            elif not (scored.equal(reference[0]) and numbers.equal(reference[1])):
                raise AssertionError("short and long windows score different reference bytes")
        denominators[style] = dict(solution_bytes=len(scored), number_bytes=len(numbers))

    budget = args.tokens_per_step * args.steps
    runs = []
    for index, seed in enumerate(args.seeds):
        streams = {style: token_stream(docs[style], seed, budget) for style in FORMATS}
        initial = None
        arms = [(c, style) for c in contexts for style in FORMATS]
        for train_context, style in arms if index % 2 == 0 else reversed(arms):
            torch.manual_seed(seed)
            model = Decoder(args.long, fixed_positions=True)
            weight_hash = initial_weights(model)
            if initial is not None and initial != weight_hash:
                raise AssertionError("unmatched model initialization for a paired seed")
            initial = weight_hash
            model.to(device)
            stream, coverage = streams[style]
            batch = args.tokens_per_step // train_context
            elapsed = fit(model, stream, args.steps, batch, train_context, device)
            evaluations = {}
            for c in contexts:
                evaluations[c] = {
                    "teacher_forced": {
                        s: evaluate(model, w, args.eval_batch, device)
                        for s, w in windows[c].items()
                    },
                    "greedy_question_only": greedy_check(
                        model, greedy_rows, c, args.eval_batch, device, with_work=False, limit=256
                    ),
                }
            runs.append(
                {
                    "seed": seed,
                    "style": style,
                    "training_context": train_context,
                    "batch": batch,
                    "trainable_parameters": sum(
                        p.numel() for p in model.parameters() if p.requires_grad
                    ),
                    "initial_trainable_weights_sha256": weight_hash,
                    "ordered_stream_u16le_sha256": hashlib.sha256(
                        stream.numpy().astype("<u2").tobytes()
                    ).hexdigest(),
                    "training_targets": len(stream) - 1,
                    **coverage,
                    "training_seconds": elapsed,
                    "evaluation_by_context": evaluations,
                }
            )
            print(f"seed {seed}, context {train_context}, format {style} finished", flush=True)
    return {
        "source": {"revision": SOURCE, "sha256": SPLITS},
        "split": {
            "eligible_training_questions": len(train),
            "excluded": removed,
            "evaluation_rows": len(held_out),
            "evaluation_questions_sha256": hashlib.sha256(
                "\n".join(r["question"] for r in held_out).encode()
            ).hexdigest(),
        },
        "budget": {
            "tokens_per_update": args.tokens_per_step,
            "updates": args.steps,
            "seeds": args.seeds,
        },
        "target_counts": denominators,
        "initial_and_decode_coverage": {c: prompt_coverage(greedy_rows, c, 256) for c in contexts},
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": str(device),
            "hardware": (
                torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
            ),
        },
        "paired_format_effects": format_effects(runs, contexts, args.seeds),
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/context-ablation.json"))
    parser.add_argument("--short", type=int, default=128)
    parser.add_argument("--long", type=int, default=1024)
    parser.add_argument("--tokens-per-step", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--eval-rows", type=int, default=512)
    parser.add_argument("--greedy-rows", type=int, default=128)
    parser.add_argument("--eval-batch", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    report = context_report(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
