"""Test coalesced Analyzer reads against changed bytes and legacy manifests."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path, PurePosixPath
from shutil import copytree
from tempfile import TemporaryDirectory


def path(root, descriptor):
    return root.joinpath(*PurePosixPath(descriptor['path']).parts[1:])


def verify(implementation, package, output):
    spec = spec_from_file_location('candidate_lookup', implementation)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory) / 'experiment'
        copytree(package, root)
        manifest_path = root / 'manifest.json'
        manifest = json.loads(manifest_path.read_bytes())
        pool = next(row for row in manifest['artifacts'] if row['kind'] == 'candidate_pool')
        index = next(row for row in manifest['artifacts'] if row['kind'] == 'candidate_pool_index')
        entries = json.loads(path(root, index).read_bytes())['records']
        physical = sorted(entries, key=lambda key: entries[key]['offset'])
        chosen = physical[1200:1232][::-1]
        chosen.append(chosen[0])
        pool_path = path(root, pool)
        pool_path.chmod(0o600)
        manifest_path.chmod(0o600)
        pin = sha256(manifest_path.read_bytes()).hexdigest()
        with module.open_candidate_lookup(root, manifest_sha256=pin) as read:
            expected = read(chosen)
            assert [row['record_id'] for row in expected] == chosen
            damaged_id = chosen[5]
            at = entries[damaged_id]['offset'] + 17
            with pool_path.open('r+b') as stream:
                stream.seek(at)
                original = stream.read(1)
                stream.seek(at)
                stream.write(bytes([original[0] ^ 1]))
                stream.flush()
            try:
                read(chosen)
            except ValueError as error:
                assert f'Candidate record digest mismatch: {damaged_id}' in str(error), error
            else:
                raise AssertionError('Changed candidate escaped verification')
            with pool_path.open('r+b') as stream:
                stream.seek(at)
                stream.write(original)
                stream.flush()
            assert read(chosen) == expected
        manifest['artifacts'].remove(index)
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        old_pin = sha256(manifest_path.read_bytes()).hexdigest()
        with module.open_candidate_lookup(root, manifest_sha256=old_pin) as read:
            assert read(chosen) == expected and read(chosen[::-1]) == expected[::-1]
    output.write_text(json.dumps({'ordered_rows': len(expected), 'duplicate_id_preserved': True,
        'same_size_edit_rejected': True, 'restored_bytes_read': True, 'legacy_scan_matches': True}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('implementation', type=Path)
    parser.add_argument('package', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    verify(args.implementation, args.package, args.output)
