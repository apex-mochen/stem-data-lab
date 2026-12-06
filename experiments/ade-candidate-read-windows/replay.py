"""Measure bounded coalesced reads for review pages on real Analyzer exports."""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
import random
from statistics import median
from time import perf_counter
from unittest.mock import patch


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.open_candidate_lookup


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()


def read_pages(open_session, root, pin, pages):
    with open_session(root, manifest_sha256=pin) as read:
        return [read(page) for page in pages]


class ReadCounter:
    def __init__(self, stream, sizes):
        self.stream = stream
        self.sizes = sizes

    def __enter__(self):
        self.stream.__enter__()
        return self

    def __exit__(self, *args):
        return self.stream.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def read(self, size):
        self.sizes.append(size)
        return self.stream.read(size)


def benchmark(root, readers, repeats):
    raw = (root / 'manifest.json').read_bytes()
    pin = digest(raw)
    manifest = json.loads(raw)
    files = {item['kind']: root.joinpath(*PurePosixPath(item['path']).parts[1:]).resolve()
             for item in manifest['artifacts']}
    keys = json.loads(files['candidate_pool_index'].read_bytes())['records']
    candidate_order = sorted(keys, key=lambda key: keys[key]['offset'])
    catalog = json.loads((root / 'evidence-catalog.json').read_bytes())
    assert catalog['source_manifest_binding'] == manifest['source_manifest_binding']
    selected = next(item for item in catalog['pools'] if item['pool_id'] == 'selected_examples')
    selected_ids = [row['candidate_record_id'] for row in selected['candidate_relations']]
    assert len(selected_ids) == 384
    grouped = [candidate_order[i:i+32] for i in range(1000, 1384, 32)]
    randomizer = random.Random(2139)
    for page in grouped:
        randomizer.shuffle(page)
    requests = {
        'ordered_pool_pages': [page + page[:1] for page in grouped],
        'selected_review_pages': [selected_ids[i:i+8] + selected_ids[i:i+1] for i in range(0, 384, 8)],
    }
    original_open = Path.open
    report = {'manifest_sha256': pin, 'pool_rows': len(keys), 'layouts': {}}
    for name, pages in requests.items():
        ref = read_pages(readers['original'], root, pin, pages)
        expected = digest(canonical(ref))
        del ref
        timings = {mode: [] for mode in readers}
        for lap in range(repeats):
            modes = tuple(readers)
            for mode in modes if lap % 2 == 0 else modes[::-1]:
                start = perf_counter()
                returned = read_pages(readers[mode], root, pin, pages)
                timings[mode].append(perf_counter() - start)
                assert [[row['record_id'] for row in page] for page in returned] == pages
                assert digest(canonical(returned)) == expected
                del returned
        measure = {}
        for mode, open_session in readers.items():
            sizes = []

            def tracked(path, *args, **kwargs):
                opened = original_open(path, *args, **kwargs)
                return ReadCounter(opened, sizes) if path == files['candidate_pool'] else opened

            with patch.object(Path, 'open', tracked):
                read_pages(open_session, root, pin, pages)
            measure[mode] = {'reads': len(sizes), 'bytes_read': sum(sizes), 'largest_read': max(sizes),
                             'seconds': timings[mode], 'median_seconds': median(timings[mode])}
        assert measure['original']['bytes_read'] == measure['revision']['bytes_read']
        report['layouts'][name] = {'requested_rows': sum(map(len, pages)), 'pages': len(pages),
                                   'result_sha256': expected, 'measurements': measure}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('gsm8k', 'openthoughts', 'original', 'revision', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=6)
    args = parser.parse_args()
    readers = {name: load(name, getattr(args, name)) for name in ('original', 'revision')}
    result = {pool: benchmark(getattr(args, pool).resolve(), readers, args.repeats) for pool in ('gsm8k', 'openthoughts')}
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for pool, row in result.items():
        for name, report in row['layouts'].items():
            print(pool, name, [(mode, values['reads'], round(values['median_seconds'] * 1000, 2))
                              for mode, values in report['measurements'].items()])


if __name__ == '__main__':
    main()
