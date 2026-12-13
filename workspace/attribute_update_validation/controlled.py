"""Exercise both code paths using actual Field and Human methods."""
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np

from run import BASE, FIX, HERE


def case(source, scenario):
    sys.path.insert(0, source)
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(dict(width=3, height=3, init_Human=0,
                                                      potential_Food=1.6 if scenario == 2 else 1,
                                                      ex_cost_Food=.08 if scenario == 3 else .02))
    from agents import Field, Human, neighbor_forest, neighbor_fuel_field
    from model import FossilModel
    random.seed(19)
    np.random.seed(19)
    model = FossilModel(seed=19)
    first = Human(model, model.grid[(1, 1)])
    other = Human(model, model.grid[(0, 0)])
    field = next(x for x in first.cell.agents if isinstance(x, Field))
    other.cultivate()
    field.size = .4
    rows = []

    def snapshot(phase):
        rows.append(dict(case=scenario, phase=phase, land_type=field.type,
                         potential=field.potential, extraction=field.extraction_cost,
                         transportation=field.transportation_cost, stock=field.size,
                         annual_food=field.annual_food_production,
                         owner=field.whose.unique_id if field.whose else None,
                         farm=first.farm.unique_id if first.farm else None,
                         forest_candidate=field in neighbor_forest(other, 2),
                         fuel_candidate=field in neighbor_fuel_field(other, 2)))

    def rng():
        return (random.getstate(), repr(np.random.get_state()),
                model.random.getstate(), model.rng.bit_generator.state)

    snapshot("before")
    before = rng()
    first.cultivate()
    assert before == rng()
    snapshot("immediately_after")
    assert field.type == "Farm" and first.farm is field and field.whose is first
    assert not rows[-1]["forest_candidate"] and not rows[-1]["fuel_candidate"]
    assert field.size == .4
    assert field.extraction_cost == (
        field.extraction_cost_Food if source == str(FIX) else field.extraction_cost_Wood
    )
    assert field.transportation_cost == (0 if source == str(FIX) else .01)
    if scenario == 4:
        for neighbor in model.agents_by_type[Field]:
            if neighbor.type == "Forest":
                neighbor.cultivable = False
        other.energy = 1
        other.set_target_cell()
        assert other.target_cell is first.cell
        other.fight()
        replacement = Human(model, other.target_cell)
        replacement.cultivate()
        assert replacement.farm is field and field.whose is replacement
        assert field.extraction_cost == field.extraction_cost_Food
        snapshot("after_competing_birth")
    field.step_02()
    field.step_03()
    snapshot("end_of_step")
    assert field.size == field.potential_Food
    expected = .6 if scenario != 2 or source == str(BASE) else 1.6 - .4
    assert field.annual_food_production == expected
    field.step_01()
    snapshot("next_field_step_01")
    assert (field.potential, field.extraction_cost, field.transportation_cost) == (
        field.potential_Food, field.extraction_cost_Food, 0)
    if scenario == 3:
        first.collect_eat_food()
        assert first.energy == .25 - .08 and first.food == 1
        snapshot("after_next_food")
    return rows


def main():
    rows = []
    for scenario in range(1, 7):
        for variant, source in (("baseline", BASE), ("fixed", FIX)):
            command = [sys.executable, __file__, str(source), str(scenario)]
            output = subprocess.check_output(command, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            rows.extend(dict(variant=variant, **row) for row in json.loads(output))
    with (HERE / "controlled_test_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(case(sys.argv[1], int(sys.argv[2]))))
    else:
        main()
