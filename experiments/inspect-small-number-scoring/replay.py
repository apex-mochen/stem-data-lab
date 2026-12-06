"""Compare math scorer tolerance policies on saved Inspect logs and SI controls."""
import argparse
import hashlib
import inspect
import json
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import math as math_scorer
from inspect_ai.solver import generate

math_module = import_module('inspect_ai.scorer._math')
MODEL = 'mockllm/model'
CASES = (
    ('fractional-charge', '1.6e-19', '3.2e-19', 'I'),
    ('charge-notation', '1.602176634e-19', r'1.602176634\times 10^{-19}', 'C'),
    ('planck-factor', r'6.626\times 10^{-34}', '1.0e-34', 'I'),
    ('electron-vs-proton', '9.11e-31', '1.67e-27', 'I'),
    ('sign-flip', '-1e-11', '1e-11', 'I'),
    ('nonzero-vs-zero', '5e-12', '0', 'I'),
    ('zero-vs-nonzero', '0', '5e-12', 'I'),
    ('tiny-relative-match', '1.6021766340001e-19', '1.602176634e-19', 'C'),
    ('small-rounded-fraction', '0.0000166667', r'\frac{1}{60000}', 'I'),
    ('unit-rounded-fraction', '0.3333333333', r'\frac{1}{3}', 'C'),
    ('close-small-root', '1.414213562373e-6', r'\sqrt{2}\times 10^{-6}', 'C'),
    ('trig-cancellation', r'\cos(1)\cos(2)-\frac{\cos(1)+\cos(3)}{2}', '0', 'C'),
    ('equal-zero', '0.0', '0', 'C'),
    ('large-neighbor-integer', '99999999999', '100000000000', 'I'),
    ('below-float-range', '1.6e-400', '3.2e-400', 'I'),
)


def relative_policy(left, right, sympy):
    if not all(math_module._is_numeric_expression(expr, sympy) for expr in (left, right)):
        return False
    if all(math_module._is_exact_number(expr, sympy) for expr in (left, right)):
        return False
    lhs, rhs = left.evalf(70), right.evalf(70)
    if not lhs.is_finite or not rhs.is_finite:
        return False
    error = abs(lhs - rhs).evalf(60)
    scale = max(abs(lhs).evalf(60), abs(rhs).evalf(60))
    if not scale:
        return not error
    return bool(error <= sympy.Float('1e-10', 60) * scale)


def relative_and_zero(left, right, sympy):
    if any(expr.is_zero is True for expr in (left, right)):
        return original_numeric(left, right, sympy)
    return relative_policy(left, right, sympy)


original_numeric = math_module._numeric_equivalent


def summary(log):
    return {
        str(sample.id): {
            'score': sample.scores['math'].value,
            'scorer_status': sample.scores['math'].metadata.get('math_scorer_status'),
            'tool_calls': sum(event.event == 'tool' for event in sample.events),
            'output': sample.output.completion,
        }
        for sample in log.samples
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    controls = Task(dataset=[Sample(id=key, input=f'Give the numeric value {key}.', target=target)
                             for key, _, target, _ in CASES], solver=generate(), scorer=math_scorer(timeout=8))
    model = get_model(MODEL, custom_outputs=[ModelOutput.from_content(MODEL, rf'\boxed{{{answer}}}')
                                             for _, answer, _, _ in CASES])
    diag = eval(controls, model=model, log_dir=str(args.output / 'fixtures'), display='none', max_samples=1)[0]
    assert diag.status == 'success' and len(diag.samples) == len(CASES), diag.error
    baseline = {'trajectories': read_eval_log(str(args.archive)), 'controls': read_eval_log(diag.location)}
    report = {'archive_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(),
              'scorer_source_sha256': hashlib.sha256(Path(inspect.getfile(math_module)).read_bytes()).hexdigest(),
              'expected': {key: expected for key, _, _, expected in CASES}, 'policies': {}}
    parsed = {}
    for literal in ('1.6e-400', '3.2e-400'):
        targets, error = math_module._parse_targets_worker((literal,))
        assert not error and len(targets) == 1
        parsed[literal] = str(targets[0].expression)
    assert parsed == {'1.6e-400': '0.0', '3.2e-400': '0.0'}, parsed
    report['parsed_underflow'] = parsed
    for name, policy in [('original', original_numeric), ('relative', relative_policy), ('relative_and_zero', relative_and_zero)]:
        trials = {}
        with patch.object(math_module, '_numeric_equivalent', policy):
            for kind, log in baseline.items():
                result = score(log, math_scorer(timeout=8), action='overwrite', display='none')
                destination = args.output / f'{kind}-{name}.eval'
                write_eval_log(result, str(destination))
                trials[kind] = summary(read_eval_log(str(destination)))
                assert len(trials[kind]) == len(log.samples)
        report['policies'][name] = trials
    source = report['policies']['original']
    for name, trials in report['policies'].items():
        reference = source['trajectories']
        assert list(trials['trajectories']) == list(reference)
        assert [(r['tool_calls'], r['output']) for r in trials['trajectories'].values()] == [
            (r['tool_calls'], r['output']) for r in reference.values()
        ]
        errors = [key for key, expected in report['expected'].items() if trials['controls'][key]['score'] != expected]
        differences = [key for key in reference if trials['trajectories'][key]['score'] != reference[key]['score']]
        print(name, len(trials['trajectories']), 'changed archive scores', differences, 'fixture mismatches', errors)
    (args.output / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
