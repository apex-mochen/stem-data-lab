"""Re-score the frozen refill comparison with native Inspect logs, offline."""

import argparse
from pathlib import Path

import inspect_ai
from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer
from inspect_ai.solver import solver

from compare_refill import HERE, QWEN_EOS, compare, file_digest, restore
from prepare import as_json, digest
from study import verdict


@solver
def recorded_completion():
    async def solve(state, generate):
        state.output = ModelOutput.from_content(
            model='frozen/qwen2.5-0.5b-instruct', content=state.metadata['completion'],
            stop_reason='stop' if state.metadata['finished'] else 'max_tokens',
        )
        state.messages.append(state.output.message)
        return state

    return solve


@scorer(metrics=[accuracy()])
def refill_terminal_number():
    async def score_answer(state, target):
        result = verdict(state.output.completion, state.output.stop_reason == 'stop', target.text)
        return Score(value=CORRECT if result['state'] == 'correct' else INCORRECT, answer=result['answer'],
                     metadata={'outcome': result['state'], 'strict_answer': result['strict_answer']})

    return score_answer


def replay(output):
    compare(HERE)
    cohort_path = HERE / 'frozen-cohort.json'
    frozen = restore(cohort_path)
    protocol = frozen['generation_protocol']
    cases = [('base', frozen['seeds'][0]), *[(arm, seed) for seed in frozen['seeds'] for arm in ('clean', 'refill')]]
    samples, expected = [], {}
    inputs = {}
    for arm, seed in cases:
        evaluate_path = HERE / f'runs/seed-{seed}/{arm}/evaluation.json'
        capture = restore(evaluate_path)
        inputs[f'{arm}:{seed}'] = file_digest(evaluate_path)
        for question, raw in zip(frozen['rows'], capture['rows'], strict=True):
            result = raw['results'][str(protocol['max_new_tokens'])]
            sample_id = f'{arm}:{seed}:{raw["source_row"]}'
            assert sample_id not in expected and question['source_row'] == raw['source_row']
            expected[sample_id] = result
            token_ids = raw['token_ids']
            samples.append(Sample(
                id=sample_id,
                input=[ChatMessageSystem(content=protocol['system']), ChatMessageUser(content=question['question'])],
                target=question['answer'],
                metadata={'completion': result['completion'], 'finished': bool(token_ids) and token_ids[-1] in QWEN_EOS,
                          'arm': arm, 'seed': seed, 'source_row': raw['source_row'], 'adapter': capture['adapter_sha256'],
                          'evaluation_sha256': inputs[f'{arm}:{seed}'], 'row_sha256': digest(as_json(raw))},
            ))
    task = Task(dataset=samples, solver=recorded_completion(), scorer=refill_terminal_number())
    output.mkdir(parents=True, exist_ok=False)
    log, = eval(task, model='mockllm/model', log_dir=str(output), display='none', max_samples=32)
    stored = read_eval_log(log.location)
    if stored.status != 'success' or stored.stats.model_usage:
        raise RuntimeError(f'Expected a successful offline Inspect log, got {stored.status}: {stored.error}')
    rescored = score(read_eval_log(log.location), refill_terminal_number(), action='overwrite', display='none')
    checked = {sample.id: sample for sample in rescored.samples}
    assert set(checked) == set(expected) and len(stored.samples) == len(expected)
    for sample in stored.samples:
        actual = sample.scores['refill_terminal_number']
        result = expected[sample.id]
        assert sample.scores == checked[sample.id].scores and sample.output.completion == result['completion']
        assert actual.metadata == {'outcome': result['state'], 'strict_answer': result['strict_answer']}
        assert actual.answer == result['answer'] and (actual.value == CORRECT) == (result['state'] == 'correct')
    result = {'model_usage': stored.stats.model_usage, 'inspect_version': inspect_ai.__version__,
              'native_format': Path(log.location).suffix, 'evaluations': len(expected), 'paired_seeds': frozen['seeds'],
              'cohort_sha256': file_digest(cohort_path), 'prediction_input_sha256': inputs}
    (output / 'inspect-receipt.json').write_bytes(as_json(result))
    print(as_json(result).decode(), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    replay(parser.parse_args().output)
