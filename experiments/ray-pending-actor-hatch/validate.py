"""Check pending-actor replay receipts and calculate the paired timing summary."""
import argparse
import json
from pathlib import Path
from statistics import median

BASE = 'base'
CANDIDATE = 'candidate'
SOURCE = 'dc5939e44b426e853bdabf578719f71890445ed1b9d536ef6ee0b491e2629e07'
NATIVE = 'c25502c6f045ac2743ea9288658fbb2fc30c5ed8'
ACTOR_POOL = {
    BASE: '174418ad635e0477eb6bef5264fd034cd07c15888b7132470162cd58a154e6c0',
    CANDIDATE: '80c35abb3d386a76e0a2b5e5804d031679bb0bfacf17d55dcd7c0b80d7e35067',
}
OUTPUT = {
    1024: 'e496ad4204d7c50c6cd33a893c38adab87b6d7bcdbfdc2928a4b3fdc8626bc9c',
    4096: '409e5a4350c0e2a323b0dcb503de955a11be831c1dd5a0752305664b09fc6042',
}


def read_pair(directory, pair, rows):
    runs = {}
    for name in (BASE, CANDIDATE):
        run = json.loads((directory / f'{pair}-{name}.json').read_text(encoding='utf-8'))
        assert run['variant'] == name and run['rows'] == rows
        assert run['source_sha256'] == SOURCE and run['output_sha256'] == OUTPUT[rows]
        assert run['actor_pool_sha256'] == ACTOR_POOL[name] and run['ray_native_commit'] == NATIVE
        assert sum(event[2] for event in run['events'] if event[0] == 'delivery') == rows
        assert run['gate_started_ns'] > 0
        runs[name] = run
    return runs


def summarize(runs):
    return {
        name: {
            'seconds': run['seconds'],
            'first_delivery_seconds': run['first_delivery_seconds'],
            'rows_while_initializer_held': run['delivered_while_initializing'],
            'rows_while_producer_pending': run['delivered_while_pending'],
            'producer_releases_while_pending': sum(
                event[0] == 'hatch_release' and 'Producer' in event[2] and event[4] > 0 for event in run['events']
            ),
            'producer_releases_with_two_ready': sum(
                event[0] == 'hatch_release' and 'Producer' in event[2] and event[3] == 2 for event in run['events']
            ),
            'producer_scaled': any(
                event[0] == 'actor_ready' and 'Producer' in event[2] and event[3] == 2 for event in run['events']
            ),
        }
        for name, run in runs.items()
    }


def main(directory, output):
    for name in ('pairs', 'ready-control', 'readiness-4096'):
        assert (directory / name / 'exit-code').read_text().strip() == '0'
    pairs = [summarize(read_pair(directory / 'pairs', pair, 1024)) for pair in (1, 2, 3)]
    for pair in pairs:
        assert pair[BASE]['rows_while_initializer_held'] == 0
        assert pair[CANDIDATE]['rows_while_initializer_held'] > 0
        assert pair[BASE]['producer_releases_while_pending'] > 0
        assert pair[CANDIDATE]['producer_releases_while_pending'] == 0
    report = {
        'paired': pairs,
        'median_seconds': {name: median(pair[name]['seconds'] for pair in pairs) for name in (BASE, CANDIDATE)},
        'one_second_control': summarize(read_pair(directory / 'ready-control', 1, 1024)),
        'ready_4096_control': summarize(read_pair(directory / 'readiness-4096', 1, 4096)),
    }
    ready = report['ready_4096_control']
    assert all(run['producer_scaled'] for run in ready.values())
    assert ready[CANDIDATE]['producer_releases_with_two_ready'] == 1
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.receipts, args.output)
