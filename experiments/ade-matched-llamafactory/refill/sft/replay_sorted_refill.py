"""Vary only the delivered row order of the published refill pack."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from compare_refill import HERE, file_digest, restore
from diagnose_refill import candidate_pool
from prepare import SYSTEM, as_json, assistant_work, engine_bind
from study import Decoder, release_decoder, write
from teacher_context_trial import score_reference_numbers
from train import run

ARM = 'refill-sorted'
ENGINE_REV = 'f7993898863202fd7bd700a0c0d736305842bab1'


def check_revision(root, expected):
    actual = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != expected:
        raise ValueError(f'Expected {expected}, found {actual} in {root}')


def bind(args):
    check_revision(args.engine, ENGINE_REV)
    sys.path.insert(0, str(args.engine))
    args.output.mkdir(parents=True, exist_ok=True)
    parent = HERE / 'packs' / 'refill'
    selection = restore(parent / 'selection-result.json')
    original_order = selection['selected_ids']
    sorted_order = sorted(original_order)
    assert sorted_order != original_order
    old, new, _ = candidate_pool(HERE)
    pool = [{'conversations': [{'from': 'user', 'value': case['question']},
                                {'from': 'assistant', 'value': assistant_work(case)}]} for case in old + new]
    raw = b''.join((json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n').encode() for row in pool)
    pool_file = args.output / 'pool.jsonl'
    pool_file.write_bytes(raw)
    pool_digest = file_digest(pool_file)
    assert pool_digest == restore(parent / 'training-binding.json')['pool_stats']['fixed_training_data_sha256']
    config = {'data': {'fixed_training_data': str(pool_file), 'fixed_training_data_sha256': pool_digest,
                       'pool_size': len(pool), 'dataset_name': 'matched'}, 'base_model': str(args.model),
              'select_size': len(sorted_order), 'judge_enrichment': {'enabled': False},
              'prompt_protocol': {'mode': 'chat_template', 'system_prompt': {'content': SYSTEM}}}
    packs = args.output / 'packs'
    packs.mkdir()
    indices = [int(candidate_id.removeprefix('openthoughts-')) for candidate_id in sorted_order]
    hashes = engine_bind(SimpleNamespace(output=packs), config, ARM, indices, pool)
    output = packs / ARM
    original = restore(parent / 'selected-examples.json')
    assert Counter(map(as_json, original)) == Counter(map(as_json, restore(output / 'selected-examples.json')))
    assert restore(output / 'selection-result.json')['selected_ids'] == sorted_order
    receipt = restore(HERE / 'packs/data-receipt.json')
    receipt['arms'] = {ARM: {'case_ids': sorted_order, 'engine_objects': hashes}}
    write(packs / 'data-receipt.json', receipt)
    write(args.output / 'order-control.json', {
        'engine': ENGINE_REV, 'pool_sha256': pool_digest, 'parent_selected_sha256': file_digest(parent / 'selected-examples.json'),
        'original_order': original_order, 'sorted_order': sorted_order, 'engine_objects': hashes,
        'identical_training_row_multiset': True,
    })


def run_arm(args):
    frozen = restore(HERE / 'frozen-cohort.json')
    check_revision(args.trainer, frozen['trainer_revision'])
    sys.path.insert(0, str(args.trainer))
    packs = args.output / 'packs'
    runs = args.output / 'runs'
    out = runs / f'seed-{args.seed}' / ARM
    if args.action == 'train':
        run(SimpleNamespace(ade=args.trainer, model=args.model, packs=packs, output=out,
                            arm=ARM, revision=frozen['trainer_revision'], seed=args.seed,
                            epochs=1, device='cuda', threads=6))
        return
    decoder = Decoder(SimpleNamespace(model=args.model, packs=packs, runs=runs, device='cuda'), args.seed, ARM)
    cohort = frozen['rows']
    protocol = frozen['generation_protocol']
    result = decoder.run(cohort, protocol['system'], (protocol['max_new_tokens'],))
    result['answer_nll'] = score_reference_numbers(decoder, cohort, protocol['system'])
    release_decoder(decoder)
    with NamedTemporaryFile(dir=out, prefix='evaluation-', suffix='.json.tmp', delete=False) as handle:
        handle.write(as_json(result))
        temporary = Path(handle.name)
    os.replace(temporary, out / 'evaluation.json')
    print(args.seed, result['stats'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('bind', 'train', 'evaluate'), required=True)
    for name in ('engine', 'trainer', 'model', 'output'):
        parser.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--seed', type=int, choices=(13, 27, 41))
    args = parser.parse_args()
    if args.action != 'bind' and args.seed is None:
        parser.error('--seed is required when training or evaluating')
    (bind if args.action == 'bind' else run_arm)(args)
