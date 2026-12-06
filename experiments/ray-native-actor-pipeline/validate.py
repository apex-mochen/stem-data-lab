"""Verify paired Ray Data replay receipts and summarize pipeline throughput."""
import argparse
import json
from pathlib import Path
from statistics import median

PINNED = {
    'ray_commit': 'c25502c6f045ac2743ea9288658fbb2fc30c5ed8',
    'input_sha256': 'dc5939e44b426e853bdabf578719f71890445ed1b9d536ef6ee0b491e2629e07',
    'output_sha256': '409e5a4350c0e2a323b0dcb503de955a11be831c1dd5a0752305664b09fc6042',
    'native_module_sha256': 'f73a20c8f1bd266137cc694ef298cbcd26cca1bed10c69b36c548520353dd1b2',
    'pool_sha256': '185ebd5d70139d8bdbf7cc60e1a9b4dadd37a93fe47d5207705ebe1fa12176fe',
    'rows': 4096,
    'lookup_calls': 1,
    'expired_actors': 0,
    'probe_closed': True,
}


def verify(directory, output):
    assert (directory / 'exit-code').read_text().strip() == '0'
    assert len(list(directory.glob('*.json'))) == 12
    report = {}
    for inventory in (0, 2048):
        receipts = {'scan': [], 'indexed': []}
        for round_no in (1, 2, 3):
            for method in receipts:
                path = directory / f'{round_no}-{inventory}-{method}.json'
                payload = json.loads(path.read_text(encoding='utf-8'))
                for key, value in PINNED.items():
                    assert payload[key] == value, (path, key, payload[key], value)
                assert payload['mode'] == method and payload['inventory'] == inventory, path
                assert 0 < payload['checked_actor_rows'] < payload['rows'], path
                assert 0 < payload['rpc_callback_seconds'] <= payload['lookup_seconds'] < payload['seconds'], path
                assert 0 < payload['seconds'] < payload['session_seconds'], path
                receipts[method].append(payload)

        pairs = []
        for scan, indexed in zip(receipts['scan'], receipts['indexed'], strict=True):
            pairs.append({
                'pipeline_throughput_change_pct': 100 * (scan['seconds'] / indexed['seconds'] - 1),
                'session_throughput_change_pct': 100 * (scan['session_seconds'] / indexed['session_seconds'] - 1),
            })
        stats = {}
        for method, runs in receipts.items():
            stats[method] = {
                'pipeline_rows_per_second': median(run['rows'] / run['seconds'] for run in runs),
                'session_rows_per_second': median(run['rows'] / run['session_seconds'] for run in runs),
                'median_pipeline_seconds': median(run['seconds'] for run in runs),
                'median_session_seconds': median(run['session_seconds'] for run in runs),
                'min_checked_actor_rows': min(run['checked_actor_rows'] for run in runs),
            }
        report[inventory] = {'methods': stats, 'paired_changes': pairs}
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify(args.receipts, args.output)
