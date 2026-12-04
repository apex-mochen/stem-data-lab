"""Check the order-only model trial against the published refill run."""

import argparse
from collections import Counter
from pathlib import Path

from compare_refill import HERE, QWEN_EOS, compare, file_digest, paired_interval, restore
from prepare import as_json
from replay_sorted_refill import ARM, ENGINE_REV
from study import summarize, verdict


def compare_order(root):
    compare(HERE)
    frozen = restore(HERE / 'frozen-cohort.json')
    cohort = frozen['rows']
    cap = str(frozen['generation_protocol']['max_new_tokens'])
    control = restore(root / 'order-control.json')
    assert control['engine'] == ENGINE_REV
    baseline_pack = HERE / 'packs/refill'
    sorted_pack = root / 'packs' / ARM
    baseline_raw = baseline_pack / 'selected-examples.json'
    sorted_raw = sorted_pack / 'selected-examples.json'
    baseline_selection = restore(baseline_pack / 'selection-result.json')['selected_ids']
    ordered_selection = restore(sorted_pack / 'selection-result.json')['selected_ids']
    assert control['parent_selected_sha256'] == file_digest(baseline_raw)
    baseline_rows, ordered_rows = restore(baseline_raw), restore(sorted_raw)
    assert control['original_order'] == baseline_selection
    assert control['sorted_order'] == ordered_selection == sorted(baseline_selection)
    assert baseline_selection != ordered_selection
    assert dict(zip(baseline_selection, baseline_rows, strict=True)) == dict(zip(ordered_selection, ordered_rows, strict=True))
    assert Counter(map(as_json, baseline_rows)) == Counter(map(as_json, ordered_rows))
    for name, expected in control['engine_objects'].items():
        assert file_digest(sorted_pack / name) == expected
    data_receipt = root / 'packs/data-receipt.json'
    expected = restore(data_receipt)
    assert expected['arms'][ARM]['case_ids'] == ordered_selection
    assert expected['arms'][ARM]['engine_objects'] == control['engine_objects']
    baseline_data = restore(HERE / 'packs/data-receipt.json')
    assert {k: v for k, v in expected.items() if k != 'arms'} == {
        k: v for k, v in baseline_data.items() if k != 'arms'
    }

    totals = {'as_delivered': 0, 'sorted': 0}
    pairs = [0] * len(cohort)
    per_seed = {}
    for seed in frozen['seeds']:
        trial = root / f'runs/seed-{seed}' / ARM
        receipt = restore(trial / 'training-receipt.json')
        output = restore(trial / 'evaluation.json')
        old = restore(HERE / f'runs/seed-{seed}/refill/evaluation.json')
        assert receipt['steps'] == 12 and receipt['epochs'] == 1
        assert receipt['ade_revision'] == frozen['trainer_revision'] and receipt['seed'] == seed
        assert receipt['adapter_sha256'] == output['adapter_sha256']
        assert receipt['selected_sha256'] == file_digest(sorted_raw)
        assert receipt['data_receipt_sha256'] == file_digest(data_receipt)
        for receipt_key, pack_key in (
            ('trainer_padded_input_tokens', 'padded_input_tokens_per_epoch'),
            ('verified_preprocessed_input_tokens', 'input_tokens_per_epoch'),
            ('verified_preprocessed_supervised_tokens', 'supervised_tokens_per_epoch'),
        ):
            assert receipt[receipt_key] == expected[pack_key]
        altered = Counter()
        for index, (question, baseline, ordered) in enumerate(zip(cohort, old['rows'], output['rows'], strict=True)):
            assert baseline['source_row'] == ordered['source_row'] == question['source_row']
            assert ordered['gold'] == question['answer']
            new = ordered['results'][cap]
            tokens = ordered['token_ids']
            assert len(tokens) == new['tokens'] <= int(cap) and QWEN_EOS.isdisjoint(tokens[:-1])
            scored = verdict(new['completion'], bool(tokens) and tokens[-1] in QWEN_EOS, question['answer'])
            assert all(new[name] == value for name, value in scored.items())
            good_a = baseline['results'][cap]['state'] == 'correct'
            good_b = new['state'] == 'correct'
            pairs[index] += good_b - good_a
            altered[f'{int(good_a)} -> {int(good_b)}'] += 1
        recalculated = summarize(output['rows'], int(cap))
        assert recalculated == output['stats'][cap]
        base = old['stats'][cap]
        per_seed[seed] = {'as_delivered': base, 'sorted': recalculated, 'correctness_transitions': altered}
        totals['as_delivered'] += base['correct']
        totals['sorted'] += recalculated['correct']
    counts = len(frozen['seeds'])
    pair_deltas = [value / counts for value in pairs]
    return {'pairs': len(cohort) * counts, 'correct': totals, 'seeds': per_seed,
            'sorted_minus_delivered': sum(pair_deltas) / len(pair_deltas),
            'paired_question_bootstrap_95': paired_interval(pair_deltas)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    raw = as_json(compare_order(args.trial))
    if args.output:
        args.output.write_bytes(raw)
    else:
        print(raw.decode(), end='')
