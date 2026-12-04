"""Trace each delivered training row and prepare a blind paired-answer review."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from compare_refill import ARMS, HERE, compare, file_digest, restore
from prepare import as_json, assistant_work, digest, read_jsonl, trace_signals


def candidate_pool(root):
    replay = restore(root.parent / 'refill-results.json')
    old = read_jsonl(root.parents[2] / 'ade-trajectory-selection/train-rollouts.jsonl', replay['old_rollouts_sha256'])
    new = read_jsonl(root.parent / 'refill-rollouts.jsonl', replay['refill_rollouts_sha256'])
    release = restore(root.parent / 'release/manifest.json')
    assert release['provenance']['rollouts_sha256'] == replay['refill_rollouts_sha256']
    admitted = {}
    for entry in release['shards']:
        for row in read_jsonl(root.parent / 'release' / entry['path'], entry['sha256']):
            assert row['id'] not in admitted
            admitted[row['id']] = row
    assert len(admitted) == release['rows']
    initial = [row for row in old if row['final'] is not None]
    accepted = [row for row in new if row['id'] in admitted]
    assert len(accepted) == len(admitted)
    return initial, accepted, admitted


def packed_sources(root):
    initial, accepted, admitted = candidate_pool(root)
    pool = initial + accepted
    selected = {}
    for arm in ARMS:
        folder = root / 'packs' / arm
        selection = restore(folder / 'selection-result.json')
        groups = {group['candidate_id'] for group in selection['selected_groups']}
        ordered = selection['selected_ids']
        assert len(ordered) == len(groups) and set(ordered) == groups
        rows = restore(folder / 'selected-examples.json')
        assert rows == restore(folder / 'realization-report.json')['selected_rows']
        for index, (candidate_id, example) in enumerate(zip(ordered, rows, strict=True)):
            pool_index = int(candidate_id.removeprefix('openthoughts-'))
            trace = pool[pool_index]
            use, answer = example['conversations']
            assert use == {'from': 'user', 'value': trace['question']}
            assert answer == {'from': 'assistant', 'value': assistant_work(trace)}
            if trace['id'] in admitted:
                source = admitted[trace['id']]
                assert source['source_row'] == trace['source_row']
                wire = (json.dumps(example, ensure_ascii=False, sort_keys=True) + '\n').encode()
                assert source['training_record_sha256'] == digest(wire)
            row = selected.setdefault(trace['id'], {
                'source_file': 'refill-rollouts.jsonl' if pool_index >= len(initial) else 'train-rollouts.jsonl',
                'source_row': trace['source_row'], 'candidate_id': candidate_id, 'pack_rows': {},
                'correct_final': trace['correct'], 'trace_penalty': trace_signals(trace),
                'calculator_steps': sum(step.get('action') == 'CALC' for step in trace['steps']),
                'step_count': len(trace['steps']), 'target': trace['target'], 'final': trace['final'],
                'training_row_sha256': digest(as_json(example)),
            })
            assert arm not in row['pack_rows']
            row['pack_rows'][arm] = index
    return selected


def outcome_pairs(root):
    frozen = restore(root / 'frozen-cohort.json')
    cap = str(frozen['generation_protocol']['max_new_tokens'])
    for seed in frozen['seeds']:
        predictions = {arm: restore(root / f'runs/seed-{seed}/{arm}/evaluation.json') for arm in ARMS}
        for question, left, right in zip(frozen['rows'], *(predictions[arm]['rows'] for arm in ARMS), strict=True):
            source = question['source_row']
            assert left['source_row'] == right['source_row'] == source
            scores = [row['results'][cap] for row in (left, right)]
            yield {'source_row': source, 'seed': seed, 'question': question['question'], 'reference': question['answer'],
                   'scores': dict(zip(ARMS, scores, strict=True))}


def paired_review(pairs):
    def key(row):
        return f"{row['source_row']}:{row['seed']}"

    strata = defaultdict(list)
    for row in pairs:
        states = [row['scores'][arm]['state'] for arm in ARMS]
        strata[tuple(state == 'correct' for state in states)].append(row)
    changing = strata[(True, False)] + strata[(False, True)]
    controls = []
    used = {row['source_row'] for row in changing}
    for group in ((True, True), (False, False)):
        for row in sorted(strata[group], key=lambda item: digest(('control:' + key(item)).encode())):
            if row['source_row'] not in used:
                controls.append(row)
                used.add(row['source_row'])
            if len(controls) == (4 if group == (True, True) else 8):
                break
    assert len(controls) == 8
    packet, crosswalk = [], {}
    for row in sorted(changing + controls, key=lambda item: digest(('position:' + key(item)).encode())):
        review_id = digest(('review:' + key(row)).encode())[:16]
        order = ARMS[::-1] if int(digest(('order:' + key(row)).encode())[0], 16) % 2 else ARMS
        card = {'review_id': review_id, 'question': row['question'], 'responses': {}}
        labels = dict(zip(('A', 'B'), order, strict=True))
        for label, arm in labels.items():
            score = row['scores'][arm]
            card['responses'][label] = {'text': score['completion'], 'finished': score['state'] != 'unfinished'}
        packet.append(card)
        crosswalk[review_id] = {'source_row': row['source_row'], 'seed': row['seed'], 'reference': row['reference'],
                                'labels': labels, 'recorded_states': {a: row['scores'][a]['state'] for a in ARMS}}
    return packet, crosswalk


def diagnose(root):
    baseline = compare(root)
    recorded = restore(root / 'results.json')
    assert json.loads(as_json(baseline)) == recorded
    sources = packed_sources(root)
    pairs = list(outcome_pairs(root))
    transitions = Counter(' -> '.join(row['scores'][arm]['state'] for arm in ARMS) for row in pairs)
    changed = [row for row in pairs if sum(row['scores'][arm]['state'] == 'correct' for arm in ARMS) == 1]
    affected_questions = len({row['source_row'] for row in changed})
    by_change = {
        name: [row for row in sources.values() if set(row['pack_rows']) == arms]
        for name, arms in (('removed', {'clean'}), ('added', {'refill'}), ('retained', set(ARMS)))
    }
    assert len(changed) == sum(row['clean_only'] + row['refill_only'] for row in baseline['seeds'].values())
    packet, crosswalk = paired_review(pairs)
    report = {
        'cohort_sha256': file_digest(root / 'frozen-cohort.json'), 'pairs': len(pairs),
        'outcome_transitions': transitions, 'correctness_discordances': len(changed),
        'distinct_discordant_questions': affected_questions,
        'review_cases': len(packet), 'concordant_review_controls': 8,
        'pack_deltas': {name: {'rows': len(rows), 'correct_finals': sum(r['correct_final'] for r in rows),
                               'calculator_rows': sum(r['calculator_steps'] > 0 for r in rows),
                               'calculator_steps': sum(r['calculator_steps'] for r in rows),
                               'trace_penalty': sum(r['trace_penalty'] for r in rows),
                               'refill_capture_rows': sum(r['source_file'] == 'refill-rollouts.jsonl' for r in rows)}
                        for name, rows in by_change.items()},
        'training_sources': sources,
    }
    return report, packet, crosswalk


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report, packet, crosswalk = diagnose(HERE)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [('diagnosis', report), ('blind-review', packet), ('review-crosswalk', crosswalk)]:
        (args.output / f'{name}.json').write_bytes(as_json(data))
