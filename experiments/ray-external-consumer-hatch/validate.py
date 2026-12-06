"""Confirm both terminal paths consumed all expected data and summarize the pause."""
import argparse
import json
from pathlib import Path
from statistics import median


def load(directory, expected_count):
    paths = sorted(directory.glob('*.json'))
    assert len(paths) == expected_count, directory
    return [json.loads(path.read_text(encoding='utf-8')) for path in paths]


def validate(directory):
    split = load(directory / 'split-receipts', 6)
    direct = load(directory / 'direct-receipts', 6)
    assert len({row['input_sha256'] for row in direct}) == 1
    for row in direct:
        assert row['first_worker_ran'] and not row['timed_out'] and row['delivered_rows'] == 1024
    assert len({row['expected_sha256'] for row in direct}) == 1
    for row in split:
        assert row['rows'] == 4096 and row['rank_rows'] == [2048, 2048]
        assert row['output_sha256'] == '409e5a4350c0e2a323b0dcb503de955a11be831c1dd5a0752305664b09fc6042'
        assert row['checks_waiting_with_queued_output'] > 0
        assert row['hatch_grants_waiting_with_queued_output'] == 0
        assert row['external_waiting_checks_with_queued_output'] == 0
    result = {}
    for variant in ('base', 'candidate'):
        items = [row for row in split if row['variant'] == variant]
        assert len(items) == 3
        result[variant] = {
            'split_median_seconds': median(row['seconds'] for row in items),
            'waiting_with_output_samples': sum(row['checks_waiting_with_queued_output'] for row in items),
            'producer_rows_during_pause': [row['producer_rows_during_pause'] for row in items],
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(validate(args.directory), indent=2) + '\n', encoding='utf-8')
