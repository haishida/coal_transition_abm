"""Post-run checks on the saved comparisons, with no model execution."""
import pandas as pd

from run import HERE, CONDITIONS, GROUPS, archived, checksum, csv_write, read_json


def verify(source_path):
    checked = []
    manifest = read_json(HERE / 'execution_environment.json')['manifest']
    for c in CONDITIONS:
        for seed in range(1, 21):
            aref = archived(c, 'A', seed)
            pre = pd.read_csv(aref / 'model.csv', nrows=31)
            original = pd.read_csv(aref / 't5_event.csv').query("phase == 'before'").iloc[0]
            forest = pd.read_csv(aref / 'forest.csv', nrows=30)
            for g in GROUPS:
                path = source_path(c, g, seed)
                source = read_json(path / 'run.json')
                csv_hashes = source.get('hashes') or source['output_sha256']
                for name, expected in csv_hashes.items():
                    assert checksum(path / name) == expected, (path, name)
                count = GROUPS[g][1]
                assert source['steps'] == 800 and source['seed'] == seed
                data = pd.read_csv(path / 'model.csv')
                assert data.Step.tolist() == [0, *range(800)]
                pd.testing.assert_frame_equal(data.iloc[:31], pre, check_dtype=False,
                                              rtol=1e-12, atol=1e-12)
                b = pd.read_csv(path / 'forest.csv', nrows=30)
                shared = forest.columns.intersection(b.columns)
                pd.testing.assert_frame_equal(forest[shared], b[shared], check_dtype=False,
                                              rtol=1e-12, atol=1e-12)
                if count:
                    assert source['manifest'] == manifest
                    event = read_json(path / 'event.json')
                    assert event['pre_digest'] == original.state_sha256, (c, g, seed)
                    assert event['step'] == 30 and event['requested'] == count
                    assert event['actual'] == len(event['targets'])
                checked.append(dict(condition=c, group=g, seed=seed, outputs_verified=len(csv_hashes),
                                    standard_rows=len(data), pre_step_30='pass',
                                    pre_state_sha256='matches_T5-A1' if count else '',
                                    status='pass'))
    csv_write(HERE / 'output_integrity.csv', checked)

    extra = []
    for c in CONDITIONS:
        for seed in range(1, 4):
            for g in 'AF':
                path = HERE / 'validation' / g / c / f'{seed:02}' / 'on'
                ref = archived(c, g, seed)
                assert checksum(path/'model.csv') == checksum(ref/'model.csv')
                columns = 0
                if g == 'F':
                    a, b = (pd.read_csv(p) for p in (path/'detail.csv', ref/'t6_step.csv'))
                    shared = a.columns.intersection(b.columns)
                    pd.testing.assert_frame_equal(a[shared], b[shared], check_dtype=False,
                                                  rtol=1e-12, atol=1e-12)
                    columns = len(shared)
                extra.append(dict(condition=c, group=g, seed=seed, standard_byte_match='pass',
                                  t6_detail_columns=columns or ''))
    csv_write(HERE / 'compatibility_details.csv', extra)
