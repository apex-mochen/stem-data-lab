"""Validate evaluation resume and scoring on frozen v0.5 inputs and Piccolo responses."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

from datajevbench.core import run_evaluation, score_run, verify_assets


def copy_inputs(source, destination):
    destination.mkdir()
    for name in ('environment.json', 'results.jsonl'):
        shutil.copyfile(source / name, destination / name)


def scores(summary):
    return {key: summary[key] for key in ('overall', 'by_subset', 'complete', 'attempted', 'errors')}


def replay(args):
    args.output.mkdir()
    benchmark = args.checkout / 'benchmark'
    assets = verify_assets(benchmark / 'records.jsonl', benchmark / 'inputs.jsonl')
    assert len(assets['inputs']) == 500
    mechanical = {'engine': 'example_adapter:create', 'model_id': 'first-label-control'}
    calls = []

    def first_label(request):
        calls.append(request['id'])
        return {'answer': request['labels'][0]}

    control = args.output / 'official-control'
    run_evaluation(assets, control, first_label, mechanical)
    assert len(calls) == 500
    full_score = score_run(assets, control, write=False)
    limited = args.output / 'mixed-diagnostic'
    copy_inputs(control, limited)
    manifest = limited / 'environment.json'
    metadata = json.loads(manifest.read_bytes())
    metadata['limit'] = 250
    manifest.write_text(json.dumps(metadata), encoding='utf-8')
    diagnosed = []
    for write in (False, True):
        try:
            summary = score_run(assets, limited, write=write)
        except ValueError as exc:
            assert 'unknown id or status' in str(exc)
            diagnosed.append({'write': write, 'rejected': True})
        else:
            diagnosed.append({'write': write, 'rejected': False,
                              'attempted': summary['attempted'], 'complete': summary['complete']})

    capture = args.piccolo.read_bytes()
    responses = {row['id']: row['result'] for row in json.loads(capture)}
    inputs = [request for request in assets['inputs'] if request['id'] in responses]
    assert len(inputs) == len(responses) == 18
    sample = {**assets, 'inputs': inputs}
    model = 'Piccolo-4B-Q4_K_M'
    identity = {
        'engine': 'datajevbench.engines:create_http',
        'engine_options': {'model_id': model, 'expected_returned_models': [model]},
        'model_id': model,
    }
    reference = args.output / 'piccolo-reference'
    run_evaluation(sample, reference, lambda request: responses[request['id']], identity)
    lines = (reference / 'results.jsonl').read_bytes().splitlines(keepends=True)
    expected = score_run(assets, reference, write=False)
    valid = args.output / 'piccolo-continued'
    copy_inputs(reference, valid)
    journal = valid / 'results.jsonl'
    prefix = b''.join(lines[:9])
    tail = b'{"status":"partial","answer":"\xe4\xb8'
    journal.write_bytes(prefix + tail)

    class RecordedEngine:
        def __init__(self):
            self.calls = []
            self.bound = []

        def bind_identity(self, descriptor):
            self.bound.append(descriptor)

        def __call__(self, request):
            self.calls.append(request['id'])
            return responses[request['id']]

    engine = RecordedEngine()
    receipt = run_evaluation(sample, valid, engine, identity, resume=True)
    assert receipt['valid'] == 18 and len(engine.calls) == 9
    assert len(engine.bound) == 1
    assert journal.read_bytes().startswith(prefix)
    assert scores(score_run(assets, valid, write=False)) == scores(expected)

    damaged = args.output / 'inconsistent-piccolo'
    copy_inputs(reference, damaged)
    journal = damaged / 'results.jsonl'
    first = json.loads(lines[0])
    first_request = next(request for request in inputs if request['id'] == first['id'])
    first['prediction']['answer'] = next(label for label in first_request['labels']
                                         if label != first['prediction']['answer'])
    original = json.dumps(first).encode() + b'\n' + b''.join(lines[1:9]) + tail
    journal.write_bytes(original)
    engine = RecordedEngine()
    try:
        run_evaluation(sample, damaged, engine, identity, resume=True)
    except ValueError as exc:
        assert 'Saved prediction differs' in str(exc)
        rejected = True
    else:
        rejected = False
    preserved = journal.read_bytes() == original
    assert rejected == args.expect_verified and preserved == args.expect_verified
    assert all(record['rejected'] == args.expect_verified for record in diagnosed)
    assert len(engine.calls) == (0 if args.expect_verified else 9)
    return {
        'release': {key: assets[key] for key in ('dataset_sha256', 'inputs_sha256', 'scorer_sha256')},
        'official_tasks': len(assets['inputs']), 'official_control_score': scores(full_score),
        'mixed_diagnostic': diagnosed, 'declared_diagnostic_limit': 250,
        'piccolo': {
            'captured_responses_sha256': sha256(capture).hexdigest(),
            'retained': 9, 'replayed': 9, 'matched_score': scores(expected),
            'inconsistent_prediction_rejected': rejected,
            'inconsistent_journal_preserved': preserved,
            'callbacks_after_inconsistent_prefix': len(engine.calls), 'fresh_model_calls': 0,
        },
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkout', 'piccolo', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--expect-verified', action='store_true')
    args = parser.parse_args()
    result = replay(args)
    (args.output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
