"""Train and evaluate both frozen refill packs using one local CUDA device."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parents[1]
sys.path[:0] = [str(MATCHED), str(MATCHED.parent / 'ade-generation-calibration')]

from study import Decoder, file_digest, release_decoder, restore, write
from teacher_context_trial import score_reference_numbers
from train import run


def execute(args, frozen):
    for index, seed in enumerate(frozen['seeds']):
        arms = ['clean', 'refill'] if index % 2 == 0 else ['refill', 'clean']
        if index == 0:
            arms.insert(0, 'base')
        for arm in arms:
            for action in (('evaluate',) if arm == 'base' else ('train', 'evaluate')):
                subprocess.run([
                    sys.executable, __file__, '--ade', str(args.ade), '--model', str(args.model),
                    '--runs', str(args.runs), '--action', action, '--seed', str(seed), '--arm', arm,
                ], check=True)


def run_arm(args, frozen):
    sys.path.insert(0, str(args.ade))
    if file_digest(args.model / 'model.safetensors') != restore(HERE / 'packs/data-receipt.json')['model']['weight_sha256']:
        raise ValueError('The checkpoint weights differ from the frozen Qwen2.5 model')
    out = args.runs / f'seed-{args.seed}' / args.arm
    if args.action == 'train':
        if (out / 'training-receipt.json').exists():
            return
        run(SimpleNamespace(ade=args.ade, model=args.model, packs=HERE / 'packs', output=out,
                            arm=args.arm, revision=frozen['trainer_revision'], seed=args.seed,
                            epochs=1, device='cuda', threads=6))
        return
    if (out / 'evaluation.json').exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    decoder = Decoder(SimpleNamespace(model=args.model, packs=HERE / 'packs', runs=args.runs, device='cuda'),
                      args.seed, args.arm)
    protocol = frozen['generation_protocol']
    cohort = frozen['rows']
    result = decoder.run(cohort, protocol['system'], (protocol['max_new_tokens'],))
    result['answer_nll'] = score_reference_numbers(decoder, cohort, protocol['system'])
    release_decoder(decoder)
    write(out / 'evaluation.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('ade', 'model', 'runs'):
        parser.add_argument('--' + key, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--action', default='all', choices=('all', 'train', 'evaluate'))
    parser.add_argument('--seed', type=int, choices=(13, 27, 41))
    parser.add_argument('--arm', choices=('base', 'clean', 'refill'))
    args = parser.parse_args()
    if args.action != 'all' and (args.seed is None or args.arm is None):
        parser.error('--seed and --arm are required for a single action')
    if args.action == 'train' and args.arm == 'base':
        parser.error('the base arm only runs evaluation')
    frozen = restore(HERE / 'frozen-cohort.json')
    head = subprocess.check_output(['git', '-C', str(args.ade), 'rev-parse', 'HEAD'], text=True).strip()
    if head != frozen['trainer_revision']:
        raise ValueError(f'Expected ADE trainer {frozen["trainer_revision"]}, found {head}')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if args.action == 'all':
        execute(args, frozen)
    else:
        run_arm(args, frozen)


if __name__ == '__main__':
    main()
