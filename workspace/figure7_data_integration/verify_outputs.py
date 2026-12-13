"""Independent checks of serialized F7-001 outputs and expected key coverage."""
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import math
from pathlib import Path
import statistics
import sys
import zipfile


def read(directory, filename):
    with (directory / f'{filename}.csv').open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def key(row):
    return row['model_version'], row['condition_id'], int(row['seed'])


def verify(directory):
    expected = {('v0.2', f'pcf{p/2:.1f}_cr{c/10:.1f}_exc{e/100:.2f}', s)
                for p, c, e, s in itertools.product(range(1, 11), range(1, 11),
                                                     range(1, 11), range(1, 101))}
    expected_csv = Counter(map(key, read(directory, 'expected_condition_seed_inventory')))
    manifest = defaultdict(set)
    present = set()
    for row in read(directory, 'replicate_manifest'):
        if row['condition_id']:
            present.add(key(row))
        if row['validation'] == 'valid':
            manifest[key(row)].add((row['source'], row['member'], row['result_sha256']))
    actual = set()
    counts, zeros = Counter(), Counter()
    means = defaultdict(list)
    rows = late = 0
    for row in read(directory, 'figure7_replicate_summary'):
        identity = key(row)
        assert identity not in actual and identity in expected, identity
        assert (row['source'], row['member'], row['result_sha256']) in manifest[identity], identity
        actual.add(identity)
        counts[row['condition_id']] += 1
        zeros[row['condition_id']] += int(row['final_zero_population'])
        rows += int(row['data_rows'])
        late += int(row['late_rows'])
        assert int(row['valid_share_steps']) + int(row['undefined_share_steps']) == 200, identity
        assert 0 <= int(row['late_zero_population_steps']) <= 200, identity
        assert bool(row['coal_share_late_mean']) == bool(int(row['valid_share_steps'])), identity
        if row['coal_share_late_mean']:
            means[row['condition_id']].append(float(row['coal_share_late_mean']))
    condition_set = set()
    for row in read(directory, 'figure7_condition_summary'):
        condition = row['condition_id']
        assert condition not in condition_set, condition
        condition_set.add(condition)
        values = means[condition]
        assert int(row['structurally_valid_replicates']) == counts[condition], condition
        assert int(row['valid_replicates']) == len(values), condition
        assert int(row['undefined_replicates']) == counts[condition] - len(values), condition
        assert int(row['final_zero_population_replicates']) == zeros[condition], condition
        if values:
            assert math.isclose(float(row['coal_share_mean']), statistics.mean(values),
                                abs_tol=1e-12, rel_tol=1e-12), condition
    missing = set(map(key, read(directory, 'missing_replicates')))
    checks = [
        ('serialized_expected_grid', len(expected_csv), 100000,
         set(expected_csv) == expected and all(n == 1 for n in expected_csv.values())),
        ('serialized_missing_keys', len(missing), len(expected-present), missing == expected-present),
        ('serialized_condition_rows', len(condition_set), 1000, condition_set == {k[1] for k in expected}),
        ('serialized_replicate_rows', len(actual), sum(counts.values()), len(actual) == sum(counts.values())),
        ('serialized_row_totals', rows, 801*len(actual), rows == 801*len(actual)),
        ('serialized_late_rows', late, 200*len(actual), late == 200*len(actual)),
        ('serialized_condition_metrics', len(condition_set), 1000, len(condition_set) == 1000),
    ]
    return [dict(metric=name, production_value=value, independent_value=reference, passed=int(passed))
            for name, value, reference, passed in checks]


def verify_zip(directory, package):
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
        for member in archive.infolist():
            with archive.open(member) as packed, (directory / Path(member.filename).name).open('rb') as local:
                assert hashlib.file_digest(packed, 'sha256').digest() == hashlib.file_digest(local, 'sha256').digest()
        return len(archive.infolist())


if __name__ == '__main__':
    directory = Path(__file__).resolve().parent
    for result in verify(directory):
        print(result)
        assert result['passed'], result
    if len(sys.argv) > 1:
        print(f'ZIP CRC and member hash checks: {verify_zip(directory, Path(sys.argv[1]))} entries')
