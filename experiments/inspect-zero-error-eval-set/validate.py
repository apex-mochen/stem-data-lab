"""Check status, sample content, and preserved retry history from both variants."""
import json
from pathlib import Path
import sys

base, candidate = [json.loads(Path(file).read_text(encoding='utf-8')) for file in sys.argv[1:]]
assert base['variant'] == 'base' and candidate['variant'] == 'candidate'
assert base['input_sha256'] == candidate['input_sha256']
reference = base['cases']['strict']['samples']
assert len(reference) == 20
for tag, baseline in base['cases'].items():
    revised = candidate['cases'][tag]
    assert revised['success'] and revised['status'] == 'success', tag
    assert baseline['success'] == (tag == 'strict'), tag
    assert baseline['status'] == ('success' if tag == 'strict' else 'error'), tag
    assert not baseline['task_error'] and not revised['task_error'], tag
    assert baseline['sample_errors'] == revised['sample_errors'] == 0, tag
    assert baseline['samples'] == revised['samples'] == reference, tag
    expected = {'gsm8k-test:72': 1} if tag == 'zero-retry' else {}
    assert baseline['recorded_error_retries'] == revised['recorded_error_retries'] == expected, tag
    assert baseline['sample_invocations'] == revised['sample_invocations'], tag
    assert baseline['target_invocations'] == revised['target_invocations'] == (2 if expected else 0), tag
print(f'Compared {len(reference)} trajectories in all four policies')
