"""Replay real selected packs through both ADE publication routes on CPU."""

import argparse
import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

STEM_EXPERIMENTS = Path(__file__).resolve().parents[4] if len(Path(__file__).resolve().parents) > 4 else None
if STEM_EXPERIMENTS is not None and (STEM_EXPERIMENTS / 'ade-linux-delivery').is_dir():
    sys.path.insert(0, str(STEM_EXPERIMENTS / 'ade-linux-delivery'))

from handoff_integrity_replay import materialized_training_inputs


def load(path):
    return json.loads(path.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(args):
    sys.path[:0] = [str(args.ade), str(args.ade / 'third_party/llamafactory/src')]
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.contracts import EngineArtifactBindingRequest
    from ade.tasks.data_selection.engine_binding import bind_engine_artifact
    from ade.tasks.data_selection.fixed_pool import build_fixed_pool_from_task
    from ade.tasks.data_selection.handler import SFTExecutor
    from ade.tasks.data_selection.realizer import SelectionRealization, SelectionRealizer

    args.output.mkdir(parents=True, exist_ok=False)
    capture = args.capture
    pin = sha(args.pool.read_bytes())
    task = {
        'base_model': str(args.tokenizer), 'select_size': 24,
        'data': {'fixed_training_data': str(args.pool), 'fixed_training_data_sha256': pin,
                 'dataset_name': 'matched', 'pool_size': args.pool_size},
        'prompt_protocol': {'mode': 'chat_template', 'system_prompt': {'content': args.system}},
    }
    inventory, data, stats = build_fixed_pool_from_task(task)
    code = (capture / 'selection.py').read_bytes()
    realizer = SelectionRealizer()
    timings = []
    for _ in range(11):
        started = perf_counter()
        realized = asyncio.run(realizer.realize(code, inventory, data, select_size=24))
        timings.append(perf_counter() - started)
    selected = realized.selection
    rows = list(realized.selected_rows)
    captured = load(capture / 'selection-result.json')
    assert {k: v for k, v in selected.items() if k != 'ordered_rows_sha256'} == captured
    assert rows == load(capture / 'selected-examples.json')
    receipt = selected.get('ordered_rows_sha256')
    assert bool(receipt) == (args.mode == 'candidate')

    io = FileEngineObjectStore(args.output / 'objects')
    executor = SFTExecutor(io=io, backend=None)
    command = TrainSFTCommand('replay', 'run', 'coord', 'plan', 'trial', 'engine://input')
    template = {'schema_version': 1, 'sft': {'request': {'judge_enrichment': {'enabled': False}}}}

    def controller(key, selected_value, row_value):
        return bind_engine_artifact(EngineArtifactBindingRequest(
            binding_uri=f'engine://{key}', compiled_kind='compiled_data_selection',
            compiled_content=code, task_config=task, engine_config=template,
            final_realization={'schema_version': 'ade.data_selection_realization.v1',
                               'selection': selected_value, 'selected_rows': row_value,
                               'candidate_pool': {'stats': stats}},
        ))

    def publish_bootstrap(key, selected_value, row_value):
        return realizer.publish_final_binding(
            io, SelectionRealization(selected_value, tuple(row_value)), root_uri=f'engine://{key}',
            dataset_name='matched', candidate_pool_ref='engine://pool', pool_stats=stats,
        )

    accepted = controller('clean-final', selected, rows)
    for obj in accepted.objects:
        io.put_bytes(obj.uri, obj.content)
    final = executor._localize_input(decode_sft_input(dict(accepted.input_payload)), command=command)
    baseline = bind_engine_artifact(EngineArtifactBindingRequest(
        binding_uri='engine://clean-boot', compiled_kind='compiled_data_selection',
        compiled_content=code, task_config=task, engine_config=template, is_baseline=True,
    ))
    for obj in baseline.objects:
        io.put_bytes(obj.uri, obj.content)
    bootstrap = executor._localize_input(decode_sft_input(dict(baseline.input_payload)), command=command)
    computed = {}
    for name, binding in (('final', final), ('bootstrap', bootstrap)):
        actual_rows = Path(binding.sft['request']['data_file'])
        assert load(actual_rows) == rows
        with redirect_stdout(sys.stderr):
            computed[name] = materialized_training_inputs(binding, args.tokenizer, args.system, args.output / name)
    assert computed['final'] == computed['bootstrap']

    original_selection = {key: value for key, value in selected.items() if key != 'ordered_rows_sha256'}
    publish_bootstrap('legacy-boot', original_selection, rows)
    legacy_ref = 'engine://legacy-boot/selection-result.json'
    old_bytes = io.read_bytes(legacy_ref)
    publish_bootstrap('legacy-boot', selected, rows)
    assert io.read_bytes(legacy_ref) == old_bytes
    controller('legacy-final', original_selection, rows)

    permuted_rows = rows.copy()
    permuted_rows[0], permuted_rows[1] = permuted_rows[1], permuted_rows[0]
    permuted_ids = deepcopy(selected)
    ids = permuted_ids['selected_ids']
    ids[0], ids[1] = ids[1], ids[0]
    altered = deepcopy(rows)
    altered[0]['conversations'][0]['value'] += ' (changed)'
    decisions = {}
    for case, metadata, row_values in (
        ('swapped_rows', selected, permuted_rows), ('swapped_ids', permuted_ids, rows),
        ('swapped_pairs', permuted_ids, permuted_rows), ('changed_row', selected, altered),
    ):
        decisions[case] = {}
        for route, produce in (('final', controller), ('bootstrap', publish_bootstrap)):
            scope = f'{case}-{route}'
            try:
                produce(scope, metadata, row_values)
            except ValueError as error:
                assert args.mode == 'candidate' and 'ordered rows SHA-256 mismatch' in str(error)
                assert not (io.root / scope).exists()
                decisions[case][route] = 'rejected before publication'
            else:
                assert args.mode == 'parent'
                decisions[case][route] = 'accepted'

    alternative_code = f'async def select_trajectories(candidate_inventory, select_size, judge):\n    return {ids!r}\n'.encode()
    alternative = asyncio.run(realizer.realize(alternative_code, inventory, data, select_size=24))
    assert list(alternative.selected_rows) == permuted_rows
    other_receipt = alternative.selection.get('ordered_rows_sha256')
    if receipt:
        assert other_receipt and receipt != other_receipt
    controller('intentional-alternate-final', alternative.selection, permuted_rows)
    publish_bootstrap('intentional-alternate-boot', alternative.selection, permuted_rows)
    result = {'mode': args.mode, 'pool_sha256': pin, 'pool_size': args.pool_size,
              'selector_sha256': sha(code), 'clean': computed, 'clean_ordered_rows_sha256': receipt,
              'alternative_ordered_rows_sha256': other_receipt, 'binding_decisions': decisions,
              'legacy_retry_bytes_unchanged': True, 'median_selection_seconds': median(timings[1:])}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ade', 'tokenizer', 'capture', 'pool', 'output'):
        parser.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--mode', choices=('parent', 'candidate'), required=True)
    parser.add_argument('--pool-size', type=int, required=True)
    parser.add_argument('--system', default='Solve the math problem step by step. End the response with #### followed by the final number.')
    run(parser.parse_args())
