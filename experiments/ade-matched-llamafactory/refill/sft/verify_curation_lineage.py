"""Reconcile staged review cases with the original STEM evidence bundle."""

import argparse
from pathlib import Path

from curation_lab.comparison_lineage import trace_comparison
from curation_lab.release import ReleaseReader

from compare_refill import file_digest, restore
from prepare import as_json


def verify(root, bundle_path, publication):
    bundle = restore(bundle_path)
    published = restore(publication)
    ids = {arm: [row['id'] for row in pack['rows']] for arm, pack in bundle['training_packs'].items()}
    stable = set(ids['clean']) & set(ids['refill'])
    removed = set(ids['clean']) - stable
    added = set(ids['refill']) - stable
    assert len(stable) == 13 and len(removed) == len(added) == 11
    references = sorted(stable | removed | added)
    with ReleaseReader(root / 'comparison', snapshot_sha256=published['comparison_sha256']) as reader:
        assert reader.provenance['bundle_sha256'] == file_digest(bundle_path)
    original_rows = {row['id']: row for arm in ('clean', 'refill') for row in bundle['training_packs'][arm]['rows']}
    transitions = {False: 0, True: 0}
    for case in bundle['pairs']:
        review_id = case['review_id']
        actual = trace_comparison(root, review_id, snapshot_sha256=published['comparison_sha256'], training_ids=references)
        assert actual['review'] == {'id': review_id, 'question': case['question'], 'responses': case['responses']}
        evidence = actual['evidence']
        assert evidence['source'] == case['source'] and evidence['seed'] == case['seed']
        assert evidence['arms'] == case['arms'] and evidence['reference_answer'] == case['reference_answer']
        assert actual['pack_members'] == ids and not actual['changed_shared_training_ids']
        for arm, recorded in evidence['links'].items():
            run = bundle['training_packs'][arm]['runs'][str(case['seed'])]
            for key, expected in {**run, **case['predictions'][arm]}.items():
                assert recorded[key] == expected
        for source in actual['training_sources']:
            record_id = source['sample_id']
            for arm, history in zip(actual['pack_members'], source['history'], strict=True):
                row = history['match']
                assert bool(row) == (record_id in ids[arm])
                if row:
                    assert row['row'] == ids[arm].index(record_id)
                    assert row['record']['training_example'] == original_rows[record_id]['training_example']
                    assert row['record']['source'] == original_rows[record_id]['source']
        labeled = [item['recorded_state'] == 'correct' for item in case['predictions'].values()]
        transitions[labeled[0] != labeled[1]] += 1
    return {**published, 'bundle_sha256': file_digest(bundle_path), 'concordant_controls': transitions[False],
            'discordant_cases': transitions[True], 'shared_training_rows': len(stable),
            'excluded_training_rows': len(removed), 'added_training_rows': len(added),
            'training_sources_verified': len(references), 'case_to_run_links_verified': len(bundle['pairs']) * 2,
            'independent_human_judgments': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'bundle', 'publication', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(as_json(verify(args.root, args.bundle, args.publication)))
