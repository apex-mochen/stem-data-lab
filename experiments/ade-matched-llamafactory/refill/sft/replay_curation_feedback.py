"""Exercise concurrent simulated returns on the published ADE review cases."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys

from curation_lab.comparison_feedback import export_packet, trace_feedback
from curation_lab.comparison_lineage import trace_comparison

from compare_refill import HERE, file_digest, restore
from prepare import as_json


def replay(output):
    publication = HERE / 'curation-lineage'
    release = publication / 'release'
    baseline = restore(publication / 'verified.json')['comparison_sha256']
    origin = {'comparison_sha256': baseline, 'reviewer': 'automated-replay', 'source': 'simulation'}
    baseline_manifest = file_digest(release / 'comparison/manifest.json')
    blank = export_packet(release, **origin)
    assert len(blank['items']) == 24
    output.mkdir(parents=True, exist_ok=False)
    (output / 'blind-packet.json').write_bytes(as_json(blank))
    batch_paths = [output / f'simulation-{i}.json' for i in range(3)]
    batches = [deepcopy(blank) for _ in batch_paths]

    for index, item in enumerate(blank['items']):
        review_id = item['id']
        observed = trace_comparison(release, review_id, snapshot_sha256=baseline)['evidence']
        verdicts = {side: observed['links'][arm]['recorded_state'] for side, arm in observed['arms'].items()}
        for side, label in verdicts.items():
            # Each packet is partial. The middle set deliberately returns A and B separately.
            batch = 0 if index < 8 else 1 if index < 16 and side == 'A' else 2
            batches[batch]['items'][index]['verdicts'][side] = label
    for path, packet in zip(batch_paths, batches, strict=True):
        path.write_bytes(as_json(packet))

    def command(root, paths, prior=None):
        cmd = [sys.executable, '-m', 'curation_lab.comparison_feedback', str(root), '--comparison', baseline,
               '--reviewer', origin['reviewer'], '--source', origin['source'], 'apply', *map(str, paths)]
        return cmd if prior is None else [*cmd, '--extend', prior]

    def apply(root, paths, prior=None):
        return json.loads(subprocess.check_output(command(root, paths, prior)))

    oneshot = output / 'one-shot'
    shutil.copytree(release, oneshot)
    expected = apply(oneshot, reversed(batch_paths))
    assert expected['reviewed_responses'] == 48 and expected['reviewed_pairs'] == 24
    historical = []
    for repeat in range(2):
        root = output / f'race-{repeat + 1}'
        shutil.copytree(release, root)
        initial = apply(root, batch_paths[:1])
        assert initial['reviewed_responses'] == 16 and initial['reviewed_pairs'] == 8
        initial_sha = initial['receipt_sha256']
        candidates = batch_paths[1:][::(1 if repeat == 0 else -1)]
        running = [subprocess.Popen(command(root, [path], initial_sha), stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE) for path in candidates]
        outcomes = []
        for proc, path in zip(running, candidates, strict=True):
            stdout, stderr = proc.communicate(timeout=60)
            outcomes.append((proc.returncode, path, stdout, stderr))
        [(success, _, accepted, _)] = [item for item in outcomes if item[0] == 0]
        [(failure, stale_path, _, error)] = [item for item in outcomes if item[0] != 0]
        assert success == 0 and failure != 0 and b'current release changed' in error
        accepted = json.loads(accepted)
        finished = apply(root, [stale_path], accepted['receipt_sha256'])
        assert finished == expected and apply(root, [stale_path], accepted['receipt_sha256']) == expected
        for index, item in enumerate(blank['items']):
            review_id = item['id']
            previous = trace_feedback(root, review_id, **origin, receipt_sha256=initial_sha)
            final = trace_feedback(root, review_id, **origin, receipt_sha256=finished['receipt_sha256'])
            assert previous['evidence'] == final['evidence'] and previous['review'] == final['review']
            assert previous['feedback']['verdicts'] == (
                batches[0]['items'][index]['verdicts'] if index < 8 else {'A': None, 'B': None}
            )
            for side, arm in final['evidence']['arms'].items():
                assert final['feedback']['verdicts'][side] == final['evidence']['links'][arm]['recorded_state']
        assert file_digest(root / 'comparison/manifest.json') == baseline_manifest
        assert not (root / 'returned' / baseline / 'human').exists()
        historical.append(initial_sha)
    assert len(set(historical)) == 1 and file_digest(release / 'comparison/manifest.json') == baseline_manifest
    result = {**expected, 'input_comparison_sha256': baseline, 'retained_first_receipt_sha256': historical[0],
              'verified_historical_and_final_cases': len(blank['items']), 'races': len(historical),
              'stale_publications_rejected': len(historical), 'identical_retries': len(historical),
              'independent_human_judgments': 0}
    (output / 'replay-receipt.json').write_bytes(as_json(result))
    print(as_json(result).decode(), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    replay(parser.parse_args().output.resolve())
