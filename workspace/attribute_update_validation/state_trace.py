"""Representative phase trace, including actual food intake and RNG state."""
import csv
import hashlib
import json
import os
import pickle
import random
import subprocess
import sys

import numpy as np

from run import BASE, FIX, HERE, read, save

CONDITION = "pcf3.0_cr0.8_exc0.05"
SEED = 1


def digest(value):
    return hashlib.sha256(pickle.dumps(value)).hexdigest()


def trace(source, variant):
    sys.path.insert(0, source)
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(dict(fuel_needs_pc=3., cultivable_rate=.8,
                                                      ex_cost_Coal=.05))
    from agents import Field, Human
    from model import FossilModel

    fields_pending = {}
    events = []
    rows = []
    food_all = 0
    births = []
    cultivate = Human.cultivate
    update = Field.update_attribute
    eat = Human.collect_eat_food
    birth = Human.off_spring

    def attrs(field):
        return field.potential, field.extraction_cost, field.transportation_cost

    def tracked_cultivate(human):
        cell = human.cell
        if cell is None:
            return cultivate(human)
        field = next(agent for agent in cell.agents if isinstance(agent, Field))
        forest = field.type == "Forest"
        result = cultivate(human)
        if forest and field.type == "Farm":
            sim = human.model
            expected = field.potential_Food, field.extraction_cost_Food, 0
            phase = "initial" if not hasattr(sim, "df") else (
                "birth" if births else "introduction"
            )
            event = dict(phase=phase, step=sim.step_counter, x=cell.coordinate[0],
                         y=cell.coordinate[1], owner=human.unique_id,
                         potential=field.potential, extraction=field.extraction_cost,
                         transportation=field.transportation_cost,
                         expected_potential=expected[0], expected_extraction=expected[1],
                         expected_transportation=expected[2], mismatch=attrs(field) != expected,
                         resolution_step=sim.step_counter, resolution_phase=phase)
            events.append(event)
            if event["mismatch"]:
                event.update(resolution_step=None, resolution_phase=None)
                fields_pending[field.unique_id] = len(events) - 1
        return result

    def tracked_update(field):
        result = update(field)
        idx = fields_pending.get(field.unique_id)
        if idx is not None:
            step = field.model.step_counter
            phase = "birth_takeover" if births else "field_step_01"
            events[idx].update(resolution_step=step, resolution_phase=phase)
            del fields_pending[field.unique_id]
        return result

    def tracked_eat(human):
        nonlocal food_all
        result = eat(human)
        food_all += human.food
        return result

    def tracked_birth(human):
        births.append(True)
        try:
            return birth(human)
        finally:
            births.pop()

    Human.cultivate = tracked_cultivate
    Field.update_attribute = tracked_update
    Human.collect_eat_food = tracked_eat
    Human.off_spring = tracked_birth

    random.seed(SEED)
    np.random.seed(SEED)
    model = FossilModel(seed=SEED)

    def capture(step):
        humans = list(model.agents_by_type.get(Human, ()))
        fields = model.agents_by_type[Field]
        h_data = [(h.unique_id, h.cell.coordinate if h.cell is not None else None, h.num,
                   h.coal_favor, h.coal_ratio, h.doll, h.food, h.wood, h.coal, h.energy,
                   h.farm.unique_id if h.farm is not None else None) for h in humans]
        f_data = [(f.unique_id, f.type, f.size, f.annual_food_production, f.cultivable,
                   f.whose.unique_id if f.whose is not None else None, tuple(f.history))
                  for f in fields]
        rows.append(dict(step=step, actual_food=food_all, humans_sha256=digest(h_data),
                         land_inventory_sha256=digest(f_data),
                         effective_attributes_sha256=digest([attrs(f) for f in fields]),
                         python_rng_sha256=digest(random.getstate()),
                         numpy_rng_sha256=digest(np.random.get_state()),
                         mesa_python_rng_sha256=digest(model.random.getstate()),
                         mesa_numpy_rng_sha256=digest(model.rng.bit_generator.state)))

    capture("initial")
    for step in range(800):
        food_all = 0
        model.step()
        capture(step)
    output = HERE / "detailed_trace" / variant
    output.mkdir(parents=True, exist_ok=True)
    model.df.to_csv(output / "model.csv", index=False)
    for name, data in (("state", rows), ("events", events)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, data[0])
            writer.writeheader()
            writer.writerows(data)


def main():
    for variant, source in (("baseline", BASE), ("fixed", FIX)):
        subprocess.run([sys.executable, __file__, str(source), variant], check=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    left = HERE / "detailed_trace/baseline"
    right = HERE / "detailed_trace/fixed"
    a_csv = (left / "model.csv").read_bytes()
    assert a_csv == (right / "model.csv").read_bytes()
    off = HERE / "runs/baseline" / CONDITION / str(SEED) / "model.csv"
    assert a_csv == off.read_bytes()
    a = read(left / "state.csv")
    b = read(right / "state.csv")
    comparison = [dict(step=x["step"], **{key: x[key] == y[key] for key in x if key != "step"})
                  for x, y in zip(a, b, strict=True)]
    assert all(value for row in comparison for key, value in row.items()
               if key not in ("step", "effective_attributes_sha256"))
    save("representative_state_trace_comparison.csv", comparison)
    save("representative_conversion_trace.csv", [
        dict(variant=variant, **row) for variant, root in (("baseline", left), ("fixed", right))
        for row in read(root / "events.csv")
    ])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        trace(sys.argv[1], sys.argv[2])
    else:
        main()
