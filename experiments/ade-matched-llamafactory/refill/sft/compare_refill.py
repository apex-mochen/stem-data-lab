"""Verify the paired refill trial and summarize held-out predictions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[2]
sys.path.insert(0, str(EXPERIMENTS / 'ade-generation-calibration'))

from study import file_digest, restore, summarize, verdict

ARMS = ('clean', 'refill')
QWEN_EOS = {151643, 151645}


def paired_interval(deltas):
    rng = random.Random(20261204)
    draws = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(20_000))
    return [draws[500], draws[19_499]]


def compare(root, runs=None):
    runs = runs or root / 'runs'
    frozen = restore(root / 'frozen-cohort.json')
    cohort = frozen['rows']
    cap = frozen['generation_protocol']['max_new_tokens']
    settings = EXPERIMENTS / 'ade-generation-calibration/development/frozen-protocol.json'
    assert frozen['generation_protocol_sha256'] == file_digest(settings)
    assert frozen['generation_protocol'] == restore(settings)['frozen']
    data_path = root / 'packs/data-receipt.json'
    pack = restore(data_path)
    for arm in ARMS:
        objects = pack['arms'][arm]['engine_objects']
        for path, digest in objects.items():
            assert file_digest(root / 'packs' / arm / path) == digest
        binding = restore(root / 'packs' / arm / 'training-binding.json')
        assert binding['input_sha256'] == {
            'data_ref': objects['selected-examples.json'],
            'info_ref': objects['dataset_info.json'],
            'selection_ref': objects['selection-result.json'],
        }

    def inspect(seed, arm):
        run = runs / f'seed-{seed}' / arm
        raw = restore(run / 'evaluation.json')
        answers = []
        for expected, actual in zip(cohort, raw['rows'], strict=True):
            assert expected['source_row'] == actual['source_row'] and expected['answer'] == actual['gold']
            result = actual['results'][str(cap)]
            tokens = actual['token_ids']
            assert len(tokens) == result['tokens'] <= cap and QWEN_EOS.isdisjoint(tokens[:-1])
            finished = bool(tokens) and tokens[-1] in QWEN_EOS
            scores = verdict(result['completion'], finished, expected['answer'])
            assert all(result[key] == value for key, value in scores.items())
            answers.append((scores['state'] == 'correct', scores['strict_answer'] == expected['answer']))
        nll = raw['answer_nll']
        assert [row['source_row'] for row in nll] == [row['source_row'] for row in cohort]
        summary = summarize(raw['rows'], cap)
        assert summary == raw['stats'][str(cap)]
        summary.update(strict_correct=sum(strict for _, strict in answers), evaluation_seconds=raw['seconds'],
                       answer_nll_per_token=sum(row['summed_nll'] for row in nll) / sum(row['tokens'] for row in nll))
        if arm != 'base':
            receipt = restore(run / 'training-receipt.json')
            assert receipt['arm'] == arm and receipt['seed'] == seed and receipt['epochs'] == 1
            assert receipt['ade_revision'] == frozen['trainer_revision']
            assert receipt['data_receipt_sha256'] == file_digest(data_path)
            assert receipt['selected_sha256'] == pack['arms'][arm]['engine_objects']['selected-examples.json']
            assert receipt['adapter_sha256'] == raw['adapter_sha256']
            assert receipt['steps'] * 2 == len(pack['arms'][arm]['case_ids']) == 24
            for receipt_key, pack_key in (
                ('trainer_padded_input_tokens', 'padded_input_tokens_per_epoch'),
                ('verified_preprocessed_input_tokens', 'input_tokens_per_epoch'),
                ('verified_preprocessed_supervised_tokens', 'supervised_tokens_per_epoch'),
            ):
                assert receipt[receipt_key] == pack[pack_key]
            summary.update(adapter_sha256=receipt['adapter_sha256'], training_seconds=receipt['metrics']['elapsed_seconds'])
        return summary, answers

    seeds = frozen['seeds']
    base, _ = inspect(seeds[0], 'base')
    scores = [0] * len(cohort)
    strict_scores = scores.copy()
    summaries = {}
    totals = {arm: Counter() for arm in ARMS}
    for seed in seeds:
        clean, clean_answers = inspect(seed, 'clean')
        refill, refill_answers = inspect(seed, 'refill')
        summaries[seed] = {'clean': clean, 'refill': refill, 'refill_only': 0, 'clean_only': 0}
        for arm, summary in zip(ARMS, (clean, refill), strict=True):
            totals[arm].update({key: summary[key] for key in ('correct', 'strict_correct', 'examples')})
        for index, ((correct_a, strict_a), (correct_b, strict_b)) in enumerate(zip(clean_answers, refill_answers, strict=True)):
            scores[index] += correct_b - correct_a
            strict_scores[index] += strict_b - strict_a
            summaries[seed]['refill_only'] += int(correct_b and not correct_a)
            summaries[seed]['clean_only'] += int(correct_a and not correct_b)

    def effect(raw):
        deltas = [count / len(seeds) for count in raw]
        return {'difference': sum(deltas) / len(deltas), 'paired_question_bootstrap_95': paired_interval(deltas)}

    return {'base': base, 'seeds': summaries, 'totals': totals, 'correct_effect': effect(scores),
            'strict_effect': effect(strict_scores), 'cohort_sha256': file_digest(root / 'frozen-cohort.json')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--runs', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.runs), indent=2, sort_keys=True))
