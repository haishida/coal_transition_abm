"""One process per repetition, using the archived A/F settings."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import resource
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'Coal_Transition_ABM_Revision_v0_6_initial_preference_seeding'))


def csv_write(path, rows):
    with path.open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(settings, seed, steps, output, observed, trace, manifest):
    os.environ['COAL_ABM_OVERRIDES'] = json.dumps(settings)
    from model import FossilModel, params
    from introduction_observation import state_digest

    start = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    model = FossilModel(seed=seed)
    if observed:
        from forest_observation import install
        from seeding_observation import SeedingObservation

        install()
        observer = SeedingObservation(params)
        model.forest_observer = model.introduction_observer = model.seeding_observer = observer

    def digest():
        return state_digest(model) + ':' + sha256(repr(np.random.get_state()).encode()).hexdigest()

    pre = []
    for step in range(steps):
        if trace and step <= params.timing_put_mine:
            pre.append(digest())
        model.step()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stage-', dir=output.parent) as stage:
        result = Path(stage) / 'result'
        result.mkdir()
        model.df.to_csv(result / 'model.csv', index=False)
        (result / 'event.json').write_text(json.dumps(model.preference_event))
        if observed:
            for name, rows in (
                ('forest', observer.rows), ('t5_step', observer.steps),
                ('t5_event', observer.event), ('t5_event_cells', observer.event_cells),
                ('detail', observer.detail), ('targets', list(observer.targets.values())),
            ):
                csv_write(result / (name + '.csv'), rows)
        meta = dict(settings=asdict(params), seed=seed, python_seed=seed, numpy_seed=seed,
                    mesa_seed=seed, manifest=manifest, observed=observed, steps=steps,
                    pre=pre, final=digest() if trace else None, seconds=time.monotonic()-start,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in result.iterdir()})
        (result / 'run.json').write_text(json.dumps(meta))
        result.rename(output)


if __name__ == '__main__':
    settings, seed, steps, output, observed, trace, manifest = sys.argv[1:]
    run(json.loads(settings), int(seed), int(steps), Path(output), observed == '1',
        trace == '1', manifest)
