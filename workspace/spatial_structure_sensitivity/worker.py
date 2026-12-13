"""One isolated repetition with atomic output publication."""
import hashlib
import json
import math
import os
import random
import resource
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(task, output):
    sys.path.insert(0, task["model"])
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(task["parameters"])
    from agents import Field, Human, _neighbor_fields
    from model import FossilModel, params
    from dataclasses import asdict
    import pandas as pd
    seed = task["seed"]
    random.seed(seed)
    np.random.seed(seed)
    start = time.monotonic()
    cpu = time.process_time()
    model = FossilModel(seed=seed)
    initialization = time.monotonic() - start
    positions = tuple(map(tuple, task["positions"]))
    assert not model.grid.torus and params.neighbor_radius == 10
    area = params.width * params.height
    assert len(model.grid.all_cells.cells) == area
    minima = {c.coordinate: min(max(abs(c.coordinate[0]-x), abs(c.coordinate[1]-y))
                               for x, y in positions) for c in model.grid.all_cells.cells}
    edges = (0, 2, 5, 10, 15, math.inf)
    bands = {pos: next(i for i, edge in enumerate(edges) if d <= edge) for pos, d in minima.items()}
    cells = Counter(bands.values())

    def state():
        return {f.cell.coordinate: (f.type, f.cultivable, f.size,
                f.whose.unique_id if f.whose else None)
                for f in model.agents_by_type[Field]}

    def fingerprint():
        def scalar(value):
            if isinstance(value, (Field, Human)):
                return value.unique_id
            if isinstance(value, (list, tuple)):
                return tuple(map(scalar, value))
            return getattr(value, "coordinate", value)
        agents = [[(key, scalar(value)) for key, value in vars(agent).items()
                   if key != "model"] for agent in model.agents]
        rng = random.getstate(), model.random.getstate(), np.random.get_state(), model.rng.bit_generator.state
        return hashlib.sha256(repr((agents, rng)).encode()).hexdigest()

    initial = []
    for pos, (kind, cultivable, stock, _) in state().items():
        residents = [a for a in model.grid[pos].agents if isinstance(a, Human)]
        initial.append(dict(x=pos[0], y=pos[1], land=kind, cultivable=cultivable,
                            forest_stock=stock if kind=="Forest" else 0,
                            farm_stock=stock if kind=="Farm" else 0,
                            population=sum(h.num for h in residents), humans=len(residents)))

    checks, snapshots, mine_rows, band_rows = [], [], [], []
    observer = None
    if task["observed"]:
        from forest_observation import ForestObservation, install, ratio

        class Observer(ForestObservation):
            def begin(self, model):
                super().begin(model)
                self.activity = defaultdict(Counter)
                self.mine = defaultdict(Counter)
                self.users = defaultdict(set)
                self.all_users = set()
                self.births = self.deaths = 0
                if model.step_counter == params.timing_put_mine:
                    self.before = state()
                    self.residents = {h.unique_id for h in model.agents_by_type.get(Human, ())}

            def after_introduction(self, model):
                if model.step_counter != params.timing_put_mine:
                    return
                after = state()
                assert set(pos for pos, row in after.items() if row[0]=="Mine") == set(positions)
                assert all(after[pos] == value for pos, value in self.before.items() if pos not in positions)
                assert {h.unique_id for h in model.agents_by_type.get(Human, ())} == self.residents
                assert all(not h.doll for h in model.agents_by_type.get(Human, ())) or params.coal_introduction_mode=="legacy"

            def fuel(self, h):
                super().fuel(h)
                a = self.activity[self.origin]
                a.update(activity_population=h.num, wood=h.wood, coal=h.coal,
                         coal_users=int(h.coal > 0))

            def acquisition(self, uid, origin, mine, amount, transport, extraction):
                distance = max(abs(origin[0]-mine[0]), abs(origin[1]-mine[1]))
                assert 0 < distance <= params.neighbor_radius
                self.mine[mine].update(coal=amount, transport=transport, extraction=extraction,
                                       mileage=amount*distance)
                self.users[mine].add(uid)
                self.all_users.add(uid)

            def end(self, model):
                super().end(model)
                row = self.rows[-1]
                step = model.step_counter
                totals = defaultdict(Counter)
                for f in model.agents_by_type[Field]:
                    pos = f.cell.coordinate
                    totals[pos][f.type] += 1
                    totals[pos]["cultivable"] += f.cultivable
                    totals[pos]["food_stock"] += f.size if f.type == "Farm" else 0
                    totals[pos]["food_regrowth"] += f.annual_food_production
                    if f.type=="Mine":
                        assert f.size >= 0 and f.initial_stock == params.init_stock_Coal / len(positions)
                        m = self.mine[pos]
                        cumulative[pos] += m["coal"]
                        if m["coal"] and pos not in onset:
                            onset[pos] = step
                        mine_rows.append(dict(Step=step,x=pos[0],y=pos[1],initial=f.initial_stock,
                            stock=f.size,coal=m["coal"],cumulative=cumulative[pos],
                            users=len(self.users[pos]),distance=ratio(m["mileage"],m["coal"]),
                            mileage=m["mileage"],transport=m["transport"],extraction=m["extraction"],
                            unit_extraction=f.extraction_cost,onset=onset.get(pos)))
                humans = model.agents_by_type.get(Human, ())
                for h in humans:
                    totals[h.cell.coordinate].update(humans=1, population=h.num,
                                                     coal_favor=int(h.coal_favor))
                grouped = defaultdict(Counter)
                for pos, total in totals.items():
                    total.update(self.activity[pos])
                    grouped[bands[pos]].update(total)
                    if seed==1 and step in (29,30,100,200,400,799):
                        snapshots.append(dict(Step=step,x=pos[0],y=pos[1],**total))
                for band in range(6):
                    g = grouped[band]
                    band_rows.append(dict(Step=step, band=band, cells=cells[band],
                        **{key:g[key] for key in ("population","humans","Farm","Forest","coal_favor",
                                                  "coal_users","wood","coal","activity_population")},
                        population_density=ratio(g["population"],cells[band]),
                        coal_share=ratio(g["coal"],g["wood"]+g["coal"])))
                coal, wood = row["activity_all_coal"],row["activity_all_wood"]
                assert math.isclose(sum(m["coal"] for m in self.mine.values()),coal,rel_tol=1e-12,abs_tol=1e-12)
                assert math.isclose(sum(g["wood"] for g in grouped.values()),wood,rel_tol=1e-12,abs_tol=1e-12)
                pop = sum(g["activity_population"] for g in grouped.values())
                row.update(humans=len(humans), dolls=sum(h.doll for h in humans),
                    births=self.births,deaths=self.deaths,
                    population_density=row["population_with_doll"]/area,
                    accessible_population=sum(t["population"] for pos,t in totals.items() if 0<minima[pos]<=10),
                    cultivable=sum(g["cultivable"] for g in grouped.values()),
                    food_stock=sum(g["food_stock"] for g in grouped.values()),
                    food_regrowth=sum(g["food_regrowth"] for g in grouped.values()),
                    activity_population=pop, activity_coal_users=len(self.all_users),
                    activity_share=ratio(coal,coal+wood),coal_per_capita=ratio(coal,pop),
                    wood_per_capita=ratio(wood,pop),fuel_per_capita=ratio(coal+wood,pop),
                    coal_per_area=coal/area,wood_per_area=wood/area)

        cumulative, onset = Counter(), {}
        install()
        observer = Observer(params.forest_recovery_rate)
        observer.mine_step, observer.mine_position, observer.exist_mine = (
            params.timing_put_mine, params.mine_position, False)
        model.forest_observer = model.introduction_observer = observer
        model.observe_coal_acquisition = observer.acquisition
        init, remove, collect = Human.__init__, Human.remove, Human.collect_fuel
        def locate_and_collect(h):
            observer.origin = h.cell.coordinate
            collect(h)
        Human.collect_fuel = locate_and_collect
        def birth(h, *args, **kwargs):
            init(h, *args, **kwargs)
            h.model.forest_observer.births += 1
        def death(h, *args, **kwargs):
            remove(h, *args, **kwargs)
            h.model.forest_observer.deaths += 1
        Human.__init__, Human.remove = birth, death

    for step in range(800):
        if task["fingerprint"] and step <= 30:
            checks.append(fingerprint())
        model.step()
    cache = model.__dict__.get("_revision_field_neighbors", {})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stage-") as tmp:
        stage = Path(tmp)/"result"
        stage.mkdir()
        model.df.to_csv(stage/"model.csv",index=False)
        pd.DataFrame(initial).to_csv(stage/"initial.csv",index=False)
        if observer:
            for name, rows in (("series",observer.rows),("mines",mine_rows),
                               ("bands",band_rows),("snapshots",snapshots)):
                if rows:
                    pd.DataFrame(rows).fillna("").to_csv(stage/f"{name}.csv",index=False)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (stage/"run.json").write_text(json.dumps(dict(status="complete", task=task,
            parameters=asdict(params), seed=seed, python_seed=seed, mesa_seed=seed,numpy_seed=seed,
            step_count=800, checks=checks,seconds=time.monotonic()-start,cpu=time.process_time()-cpu,
            initialization=initialization,cache_keys=len(cache),
            cache_references=sum(map(len,cache.values())),peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
            hashes={p.name:digest(p) for p in stage.iterdir()}), indent=2))
        stage.rename(output)


if __name__=="__main__":
    main(json.loads(sys.argv[1]), Path(sys.argv[2]))
