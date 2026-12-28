"""Build the adopted run and spatial tables from the Zenodo archives."""
import argparse
import csv
import io
import json
import math
from contextlib import ExitStack
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

from validate_production import FIELDS, digest, numbers, rows, validate_run, write


def archived_summary(data):
    reader = csv.reader(io.StringIO(data.decode()))
    header = next(reader)
    assert header[:8] == [
        'Step', 'Population', 'Annual_coal_production', 'Coal_share',
        'Coal_favor_share', 'Average_coal_ratio', 'Average_coal_cost',
        'Average_wood_cost',
    ]
    steps = numbers(data, header, [0, *range(800)])
    assert all(r[1] >= 0 and r[2] >= 0 and 0 <= r[3] <= 1 and r[7] >= 0 for r in steps)
    defined = [r[3] for r in steps[601:] if r[2] > 0 or r[7] > 0]
    return dict(defined_steps=len(defined), undefined_steps=200-len(defined),
                coal_share=math.fsum(defined)/len(defined) if defined else '',
                population='', zero_population_steps='', wood='', coal='', farm='', forest='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, help='Directory containing the published ZIP files')
    parser.add_argument('inventory', type=Path)
    parser.add_argument('settings', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    inventory = rows(args.inventory)
    assert len(inventory) == len({tuple(r[k] for k in FIELDS) for r in inventory}) == 40960
    combined, spatial_rows = [], []
    with ExitStack() as stack:
        archives = {}
        for record in inventory:
            archive = record['archive']
            assert Path(archive).name == archive
            if archive not in archives:
                archives[archive] = stack.enter_context(ZipFile(args.archives/archive))
            z = archives[archive]
            identity = {k:record[k] for k in FIELDS}
            member = record['model_member']
            if record['source'] == 'archived':
                data = z.read(member)
                assert digest(data) == record['model_sha256'], member
                summary = archived_summary(data)
            else:
                folder = ZipPath(z, at=member.rsplit('/', 1)[0]+'/')
                summary, spatial, run_hash, model_hash = validate_run(folder, record, settings)
                assert run_hash == record['record_sha256'] and model_hash == record['model_sha256'], member
                spatial_rows.extend(dict(**identity, **band) for band in spatial)
            combined.append(dict(**identity, experiment_I=record['experiment_I'],
                                 experiment_II=record['experiment_II'], **summary))
    assert len(spatial_rows) == 10800
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/'Run_Level_Results.csv', combined)
    write(args.output/'Spatial_Band_Results.csv', spatial_rows)


if __name__ == '__main__':
    main()
