"""Export the published refill comparison to Curation Lab without model calls."""

import argparse
import json
from pathlib import Path

from compare_refill import ARMS, HERE, compare, file_digest, restore
from diagnose_refill import diagnose
from prepare import as_json, digest


def build(root):
    comparison = compare(root)
    diagnosis, blind, crosswalk = diagnose(root)
    assert diagnosis == restore(root / 'diagnosis/diagnosis.json')
    assert blind == restore(root / 'diagnosis/blind-review.json')
    assert crosswalk == restore(root / 'diagnosis/review-crosswalk.json')
    frozen = restore(root / 'frozen-cohort.json')
    cohort = {row['source_row']: row for row in frozen['rows']}
    cap = str(frozen['generation_protocol']['max_new_tokens'])
    training_sources = diagnosis['training_sources']
    refill_result = restore(root.parent / 'refill-results.json')
    data_receipt = restore(root / 'packs/data-receipt.json')
    collection = restore(root.parent / 'refill-collection.json')
    train_digest = collection['splits_sha256']['train']
    assert train_digest == frozen['train_sha256']
    packs, predictions = {}, {}
    for arm in ARMS:
        pack = root / 'packs' / arm
        binding = restore(pack / 'training-binding.json')
        selection = restore(pack / 'selection-result.json')
        packed = restore(pack / 'selected-examples.json')
        index = {row['pack_rows'][arm]: (sample_id, row) for sample_id, row in training_sources.items()
                 if arm in row['pack_rows']}
        rows = []
        for position, (example, trajectory_id) in enumerate(zip(packed, selection['selected_ids'], strict=True)):
            sample_id, source = index[position]
            assert source['candidate_id'] == trajectory_id and source['training_row_sha256'] == digest(as_json(example))
            fresh = source['source_file'] == 'refill-rollouts.jsonl'
            capture_key = 'refill_rollouts_sha256' if fresh else 'old_rollouts_sha256'
            rows.append({
                'id': sample_id, 'candidate_id': trajectory_id, 'position': position, 'training_example': example,
                'source': {'split': 'train', 'row': source['source_row'], 'split_sha256': train_digest,
                           'rollout_file': source['source_file'], 'rollout_sha256': refill_result[capture_key]},
                'training_record_sha256': source['training_row_sha256'],
            })
        runs = {}
        for seed in frozen['seeds']:
            run = root / f'runs/seed-{seed}' / arm
            capture = restore(run / 'evaluation.json')
            predictions[arm, seed] = {row['source_row']: row for row in capture['rows']}
            runs[str(seed)] = {
                'adapter_sha256': capture['adapter_sha256'],
                'evaluation_sha256': file_digest(run / 'evaluation.json'),
                'training_receipt_sha256': file_digest(run / 'training-receipt.json'),
            }
        packs[arm] = {'rows': rows, 'runs': runs, 'provenance': {
            'source_pool_sha256': binding['pool_stats']['fixed_training_data_sha256'],
            'selected_examples_sha256': file_digest(pack / 'selected-examples.json'),
            'engine_binding_sha256': file_digest(pack / 'training-binding.json'),
            'selection_result_sha256': file_digest(pack / 'selection-result.json'),
            'input_tokens': data_receipt['input_tokens_per_epoch'],
            'supervised_tokens': data_receipt['supervised_tokens_per_epoch'],
            'padded_tokens': data_receipt['padded_input_tokens_per_epoch'],
        }}
    cases = []
    for card in blind:
        ref = crosswalk[card['review_id']]
        source, seed = ref['source_row'], ref['seed']
        assert cohort[source]['question'] == card['question'] and cohort[source]['answer'] == ref['reference']
        seen = {}
        for position, arm in ref['labels'].items():
            row = predictions[arm, seed][source]
            observed = row['results'][cap]
            assert card['responses'][position] == {'text': observed['completion'], 'finished': observed['state'] != 'unfinished'}
            assert observed['state'] == ref['recorded_states'][arm]
            seen[arm] = {'input_sha256': packs[arm]['runs'][str(seed)]['evaluation_sha256'],
                         'prediction_row_sha256': digest(as_json(row)), 'recorded_state': observed['state']}
        cases.append({**card, 'source': {'split': 'test', 'row': source, 'split_sha256': frozen['test_sha256'],
                                        'cohort_sha256': comparison['cohort_sha256']},
                      'seed': seed, 'arms': ref['labels'], 'reference_answer': ref['reference'], 'predictions': seen})
    return {'format': 'curation-evaluation-comparison-v1', 'training_packs': packs, 'pairs': cases}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    payload = as_json(build(HERE))
    args.output.write_bytes(payload)
    print(digest(payload))
