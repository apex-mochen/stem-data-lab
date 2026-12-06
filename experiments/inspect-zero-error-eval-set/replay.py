"""Replay Inspect eval_set at zero error tolerance on archived GSM8K tool traces."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from inspect_ai import Task, eval_set
from inspect_ai.agent import AgentSubmit, react
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.solver import solver

from archived_rollout import archived_final, calculator, frozen_model, summarize


@solver
def counter_and_fault(counters, target):
    async def observe(state, generate):
        sample_id = str(state.sample_id)
        counters[sample_id] += 1
        if sample_id == target and counters[sample_id] == 1:
            raise RuntimeError('controlled first-attempt failure before model invocation')
        return state
    return observe


def run(cases, observations, directory, policy, inject):
    inputs = [Sample(id=case['id'], input=f"[replay {case['id']}]\n{case['question']}", target=case['target'],
                     metadata={'unfinished': case['final'] is None}) for case in cases]
    counters = Counter()
    victim = cases[5]['id'] if inject else None
    task = Task(dataset=inputs,
                solver=[counter_and_fault(counters, victim), react(tools=[calculator(observations)], attempts=2,
                        submit=AgentSubmit(answer_only=True))], scorer=archived_final(True))
    start = perf_counter()
    success, logs = eval_set(task, model=frozen_model(cases), log_dir=str(directory), log_format='eval',
                             retry_attempts=2, fail_on_error=policy, max_samples=1, display='none')
    elapsed = perf_counter() - start
    assert logs and len(logs) == 1
    result = read_eval_log(logs[0].location)
    assert result.samples is not None
    samples = {str(sample.id): summarize(sample) for sample in result.samples}
    files = [read_eval_log(str(path)) for path in sorted(directory.glob('*.eval'))]
    return {
        'seconds': elapsed, 'success': success, 'status': result.status, 'task_error': bool(result.error),
        'sample_errors': sum(sample.error is not None for sample in result.samples),
        'recorded_error_retries': {str(sample.id): len(sample.error_retries) for sample in result.samples
                                   if sample.error_retries},
        'sample_invocations': sum(counters.values()), 'target_invocations': counters[victim],
        'persisted_attempts': [{'status': value.status,
                                'sample_errors': sum(sample.error is not None for sample in value.samples or [])}
                               for value in files],
        'samples': samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rollouts', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--variant', choices=('base', 'candidate'), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.rollouts.read_bytes()
    cases = [json.loads(line) for line in source.splitlines()]
    assert len(cases) == 20
    observations = {}
    for case in cases:
        for step in case['steps']:
            if step.get('action') == 'CALC':
                assert observations.setdefault(step['argument'], step['observed']) == step['observed']
    results = {}
    for tag, policy, inject in (('strict', True, False), ('integer-zero', 0, False),
                                ('float-zero', 0.0, False), ('zero-retry', 0, True)):
        results[tag] = run(cases, observations, args.output / tag, policy, inject)
        print(tag, {key: value for key, value in results[tag].items() if key != 'samples'}, flush=True)
    (args.output / 'receipt.json').write_text(json.dumps({'input_sha256': sha256(source).hexdigest(),
        'variant': args.variant, 'cases': results}, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
