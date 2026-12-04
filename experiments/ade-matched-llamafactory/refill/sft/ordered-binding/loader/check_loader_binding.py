"""Replay the real SFT input files through Engine localization and the native loader."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_bytes())


def stage(io, name, capture, variant):
    root = f'engine://{name}'
    original = load(capture / 'selected-examples.json')
    manifest = load(capture / 'dataset_info.json')
    config = load(capture / 'training-binding.json')
    selection = load(capture / 'selection-result.json')
    dataset_alias = config['dataset_name']
    alt = original[1:] + original[:1]
    assert alt != original
    info_file = 'dataset_info.json'
    loader_manifest = manifest
    if variant == 'alternate_rows':
        manifest[dataset_alias]['file_name'] = 'newer-examples.json'
    if variant == 'staged_descriptor':
        info_file = 'staged-dataset-info.json'
        loader_manifest = {dataset_alias: {**manifest[dataset_alias], 'file_name': 'newer-examples.json'}}
    if variant == 'multiple_aliases':
        manifest['next_pack'] = {**manifest[dataset_alias], 'file_name': 'newer-examples.json'}
        dataset_alias = f'{dataset_alias}, next_pack'
    if variant == 'equivalent_relative_file':
        manifest[dataset_alias]['file_name'] = './selected-examples.json'

    info_ref = f'{root}/{info_file}'
    refs = {'data_ref': f'{root}/selected-examples.json', 'info_ref': info_ref,
            'selection_ref': f'{root}/selection-result.json'}
    io.put_json(refs['data_ref'], original)
    io.put_json(refs['selection_ref'], selection)
    io.put_json(info_ref, manifest)
    if variant == 'staged_descriptor':
        io.put_json(f'{root}/dataset_info.json', loader_manifest)
    if variant in ('alternate_rows', 'staged_descriptor', 'multiple_aliases'):
        io.put_json(f'{root}/newer-examples.json', alt)
    source = {**config, **refs, 'dataset_name': dataset_alias}
    source.pop('realization_report_ref', None)
    if variant == 'legacy':
        source.pop('input_sha256')
    else:
        source['input_sha256'] = {key: hashlib.sha256(io.read_bytes(uri)).hexdigest() for key, uri in refs.items()}
    artifact = f'{root}/selection.py'
    io.put_bytes(artifact, (capture / 'selection.py').read_bytes())
    return {'schema_version': 1, 'artifact_ref': artifact,
            'sft': {'dataset': source, 'request': {'judge_enrichment': {'enabled': False}}}}


def run(args):
    base = Path(__file__).resolve()
    for root in base.parents:
        utility = root / 'ade-linux-delivery'
        if utility.is_dir():
            sys.path.insert(0, str(utility))
            break
    sys.path[:0] = [str(args.ade), str(args.ade / 'third_party/llamafactory/src')]
    from ade.core.engine import TrainSFTCommand
    from ade.engine.requests import decode_sft_input
    from ade.engine.storage.object_store import FileEngineObjectStore
    from ade.tasks.data_selection.handler import SFTExecutor
    from handoff_integrity_replay import materialized_training_inputs

    args.output.mkdir(parents=True, exist_ok=False)
    io = FileEngineObjectStore(args.output / 'objects')
    executor = SFTExecutor(io=io, backend=None)
    command = TrainSFTCommand('verify-loader', 'run', 'coord', 'plan', 'trial', 'engine://input')
    result = {'capture_ids': load(args.capture / 'selection-result.json')['selected_ids'], 'cases': {}}
    states = {'alternate_rows': 'file_name does not match data_ref',
              'staged_descriptor': 'info_ref must point to dataset_info.json',
              'multiple_aliases': 'exactly one bound dataset name'}
    for name in ('clean', 'equivalent_relative_file', 'legacy', *states):
        config = stage(io, name, args.capture, name)
        try:
            request = executor._localize_input(decode_sft_input(config), command=command)
        except ValueError as error:
            assert args.mode == 'candidate' and name in states and states[name] in str(error), (name, error)
            result['cases'][name] = {'rejected_before_loading': str(error)}
            continue
        assert args.mode == 'parent' or name not in states
        with redirect_stdout(sys.stderr):
            report = materialized_training_inputs(request, args.tokenizer, args.system, args.output / name)
        result['cases'][name] = report

    clean = result['cases']['clean']
    assert clean == result['cases']['legacy'] == result['cases']['equivalent_relative_file']
    if args.mode == 'parent':
        assert result['cases']['alternate_rows'] == result['cases']['staged_descriptor']
        assert result['cases']['alternate_rows']['ordered_token_sha256'] != clean['ordered_token_sha256']
        assert result['cases']['alternate_rows']['rows'] == clean['rows']
        assert result['cases']['multiple_aliases']['rows'] == clean['rows'] * 2
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ade', 'capture', 'tokenizer', 'output'):
        parser.add_argument('--' + name, required=True, type=lambda value: Path(value).resolve())
    parser.add_argument('--mode', choices=('parent', 'candidate'), required=True)
    parser.add_argument('--system', default='Solve the math problem step by step. End the response with #### followed by the final number.')
    run(parser.parse_args())
