"""Run one isolated condition/seed/metric and retain its standard series."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

import numpy as np


def bands(humans, center):
    occupied = set()
    coal_using = set()
    for human in humans:
        if human.doll or human.cell is None:
            continue
        coordinates = human.cell.coordinate
        occupied.add(coordinates)
        if human.coal > 0:
            coal_using.add(coordinates)
    counts = [[0, 0] for _ in range(11)]
    for x, y in occupied:
        radius = max(abs(x-center[0]), abs(y-center[1]))
        if 2 <= radius <= 10:
            counts[radius][0] += 1
            counts[radius][1] += (x, y) in coal_using
    return counts[2:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('metric', choices=['chebyshev', 'euclidean'])
    parser.add_argument('pcf_index', type=int, choices=range(1, 11))
    parser.add_argument('cr_index', type=int, choices=range(1, 11))
    parser.add_argument('exc_index', type=int, choices=range(1, 11))
    parser.add_argument('seed', type=int, choices=range(1, 101))
    parser.add_argument('output', type=Path)
    parser.add_argument('--spatial', action='store_true')
    parser.add_argument('--steps', type=int, choices=range(1, 801), default=800, metavar='1..800')
    parser.add_argument('--reference', type=Path, help='Use unmodified source for local compatibility tests')
    args = parser.parse_args()
    if args.reference and args.metric != 'chebyshev':
        parser.error('Baseline reference requires chebyshev')
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.reference:
        sys.path.insert(0, str(args.reference.resolve()))
    settings = dict(fuel_needs_pc=args.pcf_index/2, cultivable_rate=args.cr_index/10,
                    ex_cost_Coal=args.exc_index/100, tr_cost_Coal=.005, tr_cost_Wood=.01)
    os.environ['COAL_ABM_OVERRIDES'] = json.dumps(settings)
    from agents import Field, Human
    from model import FossilModel, params
    from stats import stat_annual_coal_production, stat_annual_wood_production
    random.seed(args.seed)
    np.random.seed(args.seed)
    start = time.monotonic()
    model = FossilModel(seed=args.seed, **({} if args.reference else {'transport_distance_metric': args.metric}))
    measures = []
    spatial = []
    for step in range(args.steps):
        model.step()
        assert model.step_counter == step + 1
        if step < 600 and args.steps == 800:
            continue
        coal = stat_annual_coal_production(model)
        wood = stat_annual_wood_production(model)
        fields = model.agents_by_type[Field]
        share = coal/(coal+wood) if coal+wood > 0 else None
        assert model.df.iloc[-1].Coal_share == (share if share is not None else 0)
        measures.append((step, wood, coal, share, sum(f.type == 'Farm' for f in fields),
                         sum(f.type == 'Forest' for f in fields)))
        if args.spatial:
            for radius, (n, m) in enumerate(bands(model.agents_by_type.get(Human, ()), params.mine_position), 2):
                spatial.append((step, radius, n, m, m/n if n else None))
    assert list(model.df.Step) == [0, *range(args.steps)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.run-', dir=args.output.parent))
    try:
        model.df.to_csv(stage/'model.csv', index=False)
        for name, header, rows in (
            ('measurement.csv', ['Step','Wood','Coal','Coal_share','Farm_cells','Forest_cells'], measures),
            ('spatial.csv', ['Step','radius','N','M','P'], spatial),
        ):
            if rows:
                with (stage/name).open('x', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(rows)
        from hashlib import sha256
        hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in stage.iterdir()}
        (stage/'run.json').write_text(json.dumps(dict(
            metric=args.metric, designated_seed=args.seed, python_seed=args.seed, numpy_seed=args.seed,
            mesa_seed=args.seed, pcf_index=args.pcf_index, cr_index=args.cr_index,
            exc_index=args.exc_index, steps=args.steps, spatial=args.spatial,
            settings=vars(params), wall_seconds=time.monotonic()-start, sha256=hashes,
            source='baseline' if args.reference else 'distance',
            python_rng=sha256(repr(random.getstate()).encode()).hexdigest(),
            numpy_rng=sha256(repr(np.random.get_state()).encode()).hexdigest(),
            mesa_rng=sha256(repr(model.random.getstate()).encode()).hexdigest(),
        ), indent=2)+'\n')
        import fcntl
        with (args.output.parent / '.run-completion.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.output.exists():
                raise FileExistsError(args.output)
            stage.rename(args.output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == '__main__':
    main()
