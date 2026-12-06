"""Restage both published GSM8K repair packs and verify an independent handoff."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def run(curation, comparison, action, teacher, *args):
    env = dict(os.environ, PYTHONPATH=str(curation.resolve()), PYTHONUTF8='1')
    return subprocess.run(
        [sys.executable, '-m', 'curation_lab.training_repair', str(comparison), action, str(teacher), *args],
        env=env, capture_output=True, encoding='utf-8', timeout=45,
    )


def successful(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('curation', 'comparison', 'teacher', 'archived', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = json.loads(args.archived.read_text(encoding='utf-8'))
    args.output.mkdir()
    report = {'teacher_sha256': source['teacher_sha256'], 'review_source': source['feedback']['source'], 'arms': {}}
    for name, archived in source['arms'].items():
        context = archived['review_context']
        stage_args = ('--comparison', context['comparison_sha256'], '--receipt', context['receipt_sha256'],
                      '--reviewer', context['reviewer'], '--source', context['source'], '--review-id', context['id'],
                      '--arm', name, '--teacher-snapshot', archived['teacher_sha256'], *archived['repaired_ids'])
        stage = successful(run(args.curation, args.comparison, 'stage', args.teacher, *stage_args))
        assert all(value == archived[key] for key, value in stage.items()), name
        receipt_path = args.output / f'{name}-stage.json'
        receipt_path.write_text(json.dumps(stage, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        verify_args = ('--candidate', stage['candidate_sha256'])
        plain = successful(run(args.curation, args.comparison, 'verify', args.teacher, *verify_args))
        bound = successful(run(args.curation, args.comparison, 'verify', args.teacher, *verify_args,
                               '--stage-receipt', str(receipt_path)))
        canonical = (json.dumps(stage, ensure_ascii=False, sort_keys=True) + '\n').encode()
        assert bound.pop('stage_receipt_sha256') == hashlib.sha256(canonical).hexdigest()
        assert plain == bound
        failed = []
        for key, value in (
            ('repaired_ids', stage['repaired_ids'][:-1]),
            ('corrected_target_ids', stage['corrected_target_ids'][:-1]),
            ('teacher_sha256', '0' * 64),
            ('review_context', {**stage['review_context'], 'reviewer': 'different'}),
            ('candidate_sha256', '0' * 64),
        ):
            invalid = args.output / f'{name}-{key}-mismatch.json'
            invalid.write_text(json.dumps({**stage, key: value}), encoding='utf-8')
            refusal = run(args.curation, args.comparison, 'verify', args.teacher, *verify_args,
                          '--stage-receipt', str(invalid))
            assert refusal.returncode != 0 and not refusal.stdout, refusal.stdout
            message = 'different repair candidate' if key == 'candidate_sha256' else f'verified repair in {key}'
            assert message in refusal.stderr, refusal.stderr
            failed.append(key)
        report['arms'][name] = {**plain, 'stage_receipt_sha256': hashlib.sha256(canonical).hexdigest(),
                                'rejected_mismatches': failed}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({name: [item['rows'], len(item['repaired_ids']), len(item['rejected_mismatches'])]
                      for name, item in report['arms'].items()}))


if __name__ == '__main__':
    main()
