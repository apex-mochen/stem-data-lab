"""Check both frozen tokenization modes against actual LlamaFactory rows."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from llamafactory.hparams import ModelArguments
from llamafactory.model import load_tokenizer
from replay_budget import native_rows
from train_reselection import ARMS, evaluation_tokenizer, read, special_tokens, validate_pack, verify_native_rows


def rejects(function, *args, reason):
    try:
        function(*args)
    except (ValueError, RuntimeError) as error:
        if reason not in str(error):
            raise
        return
    raise AssertionError(f"Expected rejection: {reason}")


def check(legacy, canonical, tokenizer, scratch):
    packs = [read(root / "results.json") for root in (legacy, canonical)]
    for pack in packs:
        validate_pack(pack)
        args = ModelArguments(model_name_or_path=str(tokenizer), **special_tokens(pack))
        train = load_tokenizer(args)["tokenizer"]
        evaluation = evaluation_tokenizer(tokenizer, pack)
        if (train.get_vocab() != evaluation.get_vocab()
                or train.all_special_ids != evaluation.all_special_ids):
            raise ValueError("Evaluation and training tokenizers disagree")
    if special_tokens(packs[0]) or not special_tokens(packs[1]):
        raise ValueError("Expected legacy and canonical packs, in that order")
    rejects(validate_pack, dict(packs[1], reviewer="human", review_provenance="simulation"),
            reason="simulation")
    rejects(validate_pack, dict(packs[1], add_special_tokens="<think>"), reason="thinking tokens")
    for arm, side in ARMS.items():
        ref = f"engine_objects_{side}"
        if packs[0][ref] != packs[1][ref]:
            raise ValueError("Engine objects changed between modes")
        for index, root in enumerate((legacy, canonical)):
            pack = packs[index]
            rows = native_rows(root / "objects" / arm, tokenizer, scratch / f"{arm}-{index}",
                               **special_tokens(pack))
            expected = pack[side]
            verify_native_rows(rows, expected)
            rejects(verify_native_rows, rows, packs[1-index][side], reason="sequences")
            for field in ("rows", "input_tokens", "supervised_tokens"):
                rejects(verify_native_rows, rows, {**expected, field: expected[field]+1}, reason="budget")
            print(arm, index, len(rows), "matched, cross-mode and three budget edits rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "canonical", "tokenizer"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        check(args.legacy.resolve(), args.canonical.resolve(), args.tokenizer.resolve(), Path(directory))
