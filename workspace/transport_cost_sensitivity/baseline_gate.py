"""Compare the twelve T11 baseline runs with their hashed Figure 7 members."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import csv
import hashlib
import io
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'Coal_Transition_ABM_Revision_v0_2_attribute_update_fix'
CONDITIONS = [(1, .8, .05), (2.5, .6, .01), (2.5, .8, .01),
              (2.5, .6, .05), (2.5, .8, .05), (4, .8, .05)]


def compare(task):
    condition, seed, ref = task
    overrides = dict(zip(('fuel_needs_pc', 'cultivable_rate', 'ex_cost_Coal'), CONDITIONS[condition - 1]))
    with TemporaryDirectory(prefix='t11-gate-') as tmp:
        output = Path(tmp)
        subprocess.run([sys.executable, '-B', str(ROOT / 'attribute_update_validation/worker.py'),
                        str(SOURCE), json.dumps(overrides), str(seed), str(output)], check=True)
        result = (output / 'model.csv').read_bytes()
    with ZipFile(ROOT / ref['source']) as archive:
        original = archive.read(ref['member'])
    assert hashlib.sha256(original).hexdigest() == ref['result_sha256']
    left, right = [list(csv.reader(io.StringIO(data.decode()))) for data in (original, result)]
    assert len(left) == len(right) == 802 and left[0] == right[0]
    assert all([int(r[0]) for r in rows[1:]] == [0, *range(800)] for rows in (left, right))
    changes = []
    for name, x, y in zip(left[0], zip(*left[1:]), zip(*right[1:])):
        xx, yy = list(map(Decimal, x)), list(map(Decimal, y))
        assert all(v.is_finite() for v in xx + yy)
        errors = [abs(a-b) for a,b in zip(xx, yy)]
        material = sum(e > Decimal('1e-12') * max(1, abs(a)) for a, e in zip(xx, errors))
        if any(errors):
            changes.append((name, str(max(errors)), material))
    row = dict(condition=f'trans_{condition:02}', seed=seed, archive=ref['source'],
               member=ref['member'], reference_sha256=ref['result_sha256'],
               calculated_sha256=hashlib.sha256(result).hexdigest(), byte_equal=original == result,
               numeric_equal=not changes, material_cells=sum(c[2] for c in changes),
               changed_columns=json.dumps(changes))
    print(row, flush=True)
    return row


def main():
    lookup = {}
    with (ROOT / 'figure7_data_integration/replicate_manifest.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['validation'] == 'valid':
                lookup[row['condition_id'], int(row['seed'])] = row
    tasks = []
    for idx, (p, c, e) in enumerate(CONDITIONS, start=1):
        identifier = f'pcf{p:.1f}_cr{c}_exc{e}'
        for seed in ((1, 2, 3) if idx in (1, 4, 6) else (1,)):
            tasks.append((idx, seed, lookup[identifier, seed]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(compare, tasks))
    with (HERE / 'validation_results.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if any(r['material_cells'] for r in rows):
        sys.exit('Material difference detected')


if __name__ == '__main__':
    main()
