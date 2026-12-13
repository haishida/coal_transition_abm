"""Execute one approved repetition in an isolated process."""
import csv
import hashlib
import json
import os
import random
import resource
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

def run(root, task, output, manifest):
    os.environ['COAL_ABM_OVERRIDES'] = json.dumps(task['parameters'])
    sys.path.insert(0, str(root))
    from agents import Field, Human, _neighbor_fields, distance_cell
    from mesa.discrete_space import Cell
    from model import FossilModel, params

    seed = task['seed']
    started = datetime.now(timezone.utc).isoformat()
    start, cpu = time.perf_counter(), time.process_time()
    random.seed(seed)
    np.random.seed(seed)
    model = FossilModel(seed=seed)
    effective = json.loads(json.dumps(asdict(params)))
    assert effective == task['parameters']
    assert not model.grid.torus
    assert len(model.grid.all_cells.cells) == params.width * params.height
    if task['observed']:
        from forest_observation import ForestObservation, install
        install()
        observer = ForestObservation(params.forest_recovery_rate)
        observer.mine_step, observer.mine_position, observer.exist_mine = (
            params.timing_put_mine, params.mine_position, params.exist_mine)
        model.forest_observer = observer
    initialized = time.perf_counter()
    checks = {}
    if task['stage'] == 'validation':
        def fingerprint():
            fields = [(f.cell.coordinate, f.type, f.cultivable, f.size,
                       f.whose.unique_id if f.whose else None) for f in model.agents_by_type[Field]]
            humans = [(h.unique_id,h.cell.coordinate,h.num,h.food,h.energy,h.coal,h.wood,
                       h.coal_ratio,h.coal_favor,h.doll) for h in model.agents_by_type.get(Human, ())]
            return digest(repr((fields,humans,random.getstate(),model.random.getstate(),
                                np.random.get_state(),model.rng.bit_generator.state)).encode())

        checks['initial'] = fingerprint()
        checks['pre_mine'] = []
        for pos in ((0,0),(0,10),(10,10)):
            cell = model.grid[pos]
            for radius in (params.neighbor_radius, params.target_area, 1):
                expected = {(i,j) for i in range(params.height) for j in range(params.width)
                            if 0 < max(abs(i-pos[0]),abs(j-pos[1])) <= radius}
                assert {c.coordinate for c in cell.get_neighborhood(radius)} == expected
            assert distance_cell(cell,model.grid[(12,13)]) == max(abs(pos[0]-12),abs(pos[1]-13))
        assert params.target_area == 2
        # Exercise the real fuel candidate and unit-cost paths without stepping or drawing RNG.
        from types import SimpleNamespace
        for pos in ((0,0),(10,10)):
            candidates = _neighbor_fields(SimpleNamespace(model=model,cell=model.grid[pos]),params.neighbor_radius)
            assert len(candidates) == ((params.neighbor_radius+1)**2-1 if pos==(0,0)
                                       else (2*params.neighbor_radius+1)**2-1)
        from agents import Human
        sample = SimpleNamespace(cell=model.grid[(10,10)], energy=1, wood_needs=1, wood=0)
        field = SimpleNamespace(cell=model.grid[(12,13)], type='Forest', size=1,
                                transportation_cost=.01, extraction_cost=.01)
        assert abs(Human.fuel_production_plan(sample,field)[0]-.04)<1e-15

    for step in range(task['steps']):
        model.step()
        if task['stage']=='validation':
            if step < 30:
                checks['pre_mine'].append(fingerprint())
            elif step == 30:
                coords = [f.cell.coordinate for f in model.agents_by_type[Field] if f.type=='Mine']
                assert coords == [tuple(params.mine_position)]
                checks['mine_coordinates'] = coords
    finished = time.perf_counter()
    cpu_sim_end = time.process_time()
    cache = getattr(model,'_revision_field_neighbors',{})
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.stage-',dir=output.parent) as temp:
        staged = Path(temp)/'result'
        staged.mkdir()
        model.df.to_csv(staged/'model.csv',index=False)
        if task['observed']:
            write_csv(staged/'forest.csv',observer.rows)
            write_csv(staged/'introduction.csv',observer.introduction)
        entries = {p.name:digest(p.read_bytes()) for p in staged.iterdir()}
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result = dict(task=task,manifest=manifest,parameters=effective,seed=seed,python_seed=seed,
                      numpy_seed=seed,mesa_seed=seed,steps=task['steps'],status='complete',
                      started_utc=started,ended_utc=datetime.now(timezone.utc).isoformat(),
                      initialization_s=initialized-start,simulation_s=finished-initialized,
                      wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                      simulation_cpu_and_init_s=cpu_sim_end-cpu,
                      peak_rss_bytes=rss if sys.platform=='darwin' else rss*1024,
                      field_cache_keys=len(cache),field_cache_references=sum(map(len,cache.values())),
                      mesa_neighborhood_cache_entries=Cell._neighborhood.cache_info().currsize,
                      mesa_collection_cache_entries=Cell.get_neighborhood.cache_info().currsize,
                      output_bytes=sum(p.stat().st_size for p in staged.iterdir()),
                      output_sha256=entries,checks=checks)
        (staged/'run.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        staged.rename(output)

if __name__=='__main__':
    root,task,output,manifest = sys.argv[1:]
    run(Path(root),json.loads(task),Path(output),manifest)
