"""Compare warm and cold complete ADE pool compilation after a template update."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from ade.tasks.data_selection import fixed_pool
from ade.tasks.data_selection.fixed_pool import _build_fixed_pool_cached, build_fixed_pool


def snapshot(result):
    inventory, training, stats = result
    rows = [json.loads(line) for line in inventory.splitlines()]
    messages = [json.loads(line)['conversations'] for line in training.splitlines()]
    return {
        'inventory_sha256': hashlib.sha256(inventory).hexdigest(),
        'training_sha256': hashlib.sha256(training).hexdigest(),
        'conversations_sha256': hashlib.sha256(json.dumps(messages).encode()).hexdigest(),
        'rows': stats['training_rows'],
        'tokens': sum(row['token_count'] for row in rows),
    }


def replay(source, tokenizer, temp, system_prompt, check_mid_compile=False):
    with TemporaryDirectory(dir=temp) as directory:
        model = Path(directory) / 'tokenizer'
        shutil.copytree(tokenizer, model)
        template = model / 'chat_template.jinja'

        timings = {}

        def compile_pool(label):
            start = perf_counter()
            result = build_fixed_pool(str(source), str(model), system_prompt)
            timings[label] = perf_counter() - start
            return snapshot(result)

        initial = compile_pool('initial')
        unchanged = compile_pool('unchanged')
        assert initial == unchanged
        contents = template.read_bytes()
        template.write_bytes(contents + b'\nPrompt format changed: calculate and verify the final result.\n')
        warm = compile_pool('warm_after_update')
        _build_fixed_pool_cached.cache_clear()
        cold = compile_pool('cold_after_update')
        assert cold['inventory_sha256'] != initial['inventory_sha256']
        assert {result['conversations_sha256'] for result in (initial, warm, cold)} == {initial['conversations_sha256']}
        outcome = {
            'initial': initial, 'warm': warm, 'cold': cold,
            'stale': warm != cold, 'seconds': timings,
        }
        if check_mid_compile:
            _build_fixed_pool_cached.cache_clear()
            compile_uncached = fixed_pool._compile_fixed_pool

            def compile_then_change(*args):
                result = compile_uncached(*args)
                template.write_bytes(contents)
                return result

            with patch.object(fixed_pool, '_compile_fixed_pool', side_effect=compile_then_change):
                try:
                    compile_pool('interleaved')
                except ValueError as exc:
                    assert 'tokenizer changed' in str(exc)
                else:
                    raise AssertionError('Tokenizer replacement during compilation was accepted')
            assert _build_fixed_pool_cached.cache_info().currsize == 0
            assert compile_pool('restored') == initial
            outcome['interleaved_replacement_rejected'] = True
        return outcome


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source', 'tokenizer', 'temp'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--prompt-config', type=Path)
    parser.add_argument('--check-mid-compile', action='store_true')
    args = parser.parse_args()
    prompt = 'Solve the problem.'
    if args.prompt_config:
        prompt = json.loads(args.prompt_config.read_text(encoding='utf-8'))['system_prompt']
    print(json.dumps(replay(args.source, args.tokenizer, args.temp, prompt, args.check_mid_compile), indent=2))
