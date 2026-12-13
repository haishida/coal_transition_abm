"""Exercise existing agent creation and budget methods in isolated test processes."""
import csv
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from dataclasses import asdict
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Coal_Transition_ABM_Revision_v0_4_forest_regeneration"
COMMON = dict(metabo=1., eta_Human=1., forest_recovery_rate=1.,
              fix_initial_food_supply=True, mutant_rate=.05, timing_put_mine=30)

def check(bmr, cost):
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(dict(COMMON, bmr=bmr, ex_cost_Food=cost))
    sys.path.insert(0, str(SOURCE))
    from agents import Field, Human
    from model import FossilModel, params
    random.seed(1)
    model = FossilModel(seed=1)
    humans = model.agents_by_type[Human]
    fields = model.agents_by_type[Field]

    def assert_settings():
        assert humans and fields
        for human in humans:
            assert human.bmr == bmr and human.metabo == human.eta == 1.
        for field in fields:
            assert field.extraction_cost_Food == cost
            if field.type == "Farm":
                assert field.extraction_cost == cost

    fields.do("step_01")
    assert_settings()
    initial = len(humans)
    model.step_counter = 30
    model.put_mine_with_agents()
    fields.do("step_01")
    assert_settings()
    dolls = [h for h in humans if h.doll]
    assert len(dolls) == 8
    for human in dolls:
        assert human.farm.size == 1.0

    parent = dolls[0]
    parent.collect_eat_food()
    expected = 1 - bmr - cost
    assert parent.food == 1 and parent.num == 1
    assert math.isclose(parent.energy, expected, rel_tol=0, abs_tol=1e-14)
    measured = parent.energy
    before = {h.unique_id for h in humans}
    target = next(f for f in fields if f.type == "Farm" and f.whose is None) if any(
        f.type == "Farm" and f.whose is None for f in fields
    ) else next(f for f in fields if f.type == "Forest" and f.cultivable)
    with patch("agents.random.random", side_effect=[0., .5]), patch.object(
        Human, "set_target_cell", lambda h: setattr(h, "target_cell", target.cell)
    ):
        parent.off_spring()
    fields.do("step_01")
    assert_settings()
    children = [h for h in humans if h.unique_id not in before]
    assert len(children) == 1

    child = children[0]
    child.farm.size = 0.
    child.collect_eat_food()
    assert child.food == child.num == child.energy == 0.
    child.collect_fuel()
    assert child.fuel_needs == 0 and child not in humans

    parent.farm.size = 1.
    parent.collect_eat_food()
    saved = parent.fuel_needs_pc
    parent.fuel_needs_pc = 0.
    parent.update_fuel_demand()
    assert parent.fuel_needs == 0.
    parent.energy = 0.
    parent.fuel_needs_pc = saved
    parent.update_fuel_demand()
    parent.fuel = parent.fuel_needs
    parent.dead_or_alive()
    assert parent in humans
    with patch.object(Human, "set_target_cell") as attempt, patch("agents.random.random", return_value=0.):
        parent.off_spring()
        attempt.assert_not_called()
    assert parent.energy == 0.
    parent.fuel = 0.
    parent.dead_or_alive()
    assert parent not in humans
    assert params.a_1 == 0
    print(json.dumps(dict(parameters=asdict(params), initial=initial, dolls=len(dolls),
                          offspring=len(children), theoretical=expected, observed=measured,
                          zero_food=True, zero_need=True, zero_remaining=True)))

if __name__ == "__main__":
    if len(sys.argv) == 3:
        check(*map(float, sys.argv[1:]))
    else:
        results = [
            json.loads(subprocess.check_output([sys.executable, "-B", __file__, str(bmr), str(cost)]))
            for bmr, cost in itertools.product((.60, .75, .90), (.05, .02, .01))
        ]
        (HERE / "parameters.json").write_text(json.dumps(results, indent=2) + "\n")
        with (HERE.parent / "effective_parameters.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]["parameters"]))
            writer.writeheader()
            writer.writerows(x["parameters"] for x in results)
        print("PASS: all 9 settings")
