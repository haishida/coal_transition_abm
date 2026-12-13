"""Exercise mine placement and the first food, fuel and stock phases."""
import csv
import math
import os
import random
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parent.parent
mode = sys.argv[1]
sys.path.insert(0, str(root / "baseline" if mode == "v02" else root))
fix = mode == "true"
os.environ["COAL_ABM_OVERRIDES"] = '{"init_Human": 0, "fuel_needs_pc": 4, "ex_cost_Coal": 0.05}'
from agents import Field, Human, params as agent_params
from model import FossilModel, params as model_params

if mode != "v02":
    model_params.fix_initial_food_supply = fix
cases = [
    ("ordinary_forest", "Forest", 1.0, False),
    ("ordinary_farm", "Farm", 1.0, True),
    ("waste", "Waste", 0.0, False),
    ("newly_restored_forest", "Forest", 0.0, False),
    ("depleted_075", "Forest", 0.75, False),
    ("depleted_050", "Forest", 0.5, False),
    ("depleted_010", "Forest", 0.1, False),
    ("expensive_coal", "Forest", 1.0, False),
    ("nondefault_food_capacity", "Forest", 0.5, False),
]
rows = []
for case, kind, stock, occupied in cases:
    random.seed(1)
    model = FossilModel(seed=1)
    model.step_counter = 30
    center = model.grid[(10, 10)]
    cell = next(iter(center.get_neighborhood(1, include_center=False)))
    field = next(a for a in cell.agents if isinstance(a, Field))
    mine = next(a for a in center.agents if isinstance(a, Field))
    field.type, field.size = kind, stock
    if case == "nondefault_food_capacity":
        field.potential_Food = 1.25
    old = Human(model, cell) if occupied else None
    if old:
        old.cultivate()
    unrelated = next(a for a in model.grid[(0, 0)].agents if isinstance(a, Field))
    unrelated.type = "Farm"
    unrelated.size = 0.37
    outsider = Human(model, unrelated.cell)
    outsider.cultivate()
    model.put_mine_with_agents()
    assert outsider in model.agents and unrelated.size == 0.37
    new = next(a for a in cell.agents if isinstance(a, Human))
    assert new is not old and new.doll and new.coal_favor and field.type == "Farm"
    assert old is None or old not in model.agents
    placed = field.size
    expected = field.potential_Food if fix else stock
    assert placed == expected
    field.step_01()
    mine.step_01()
    if case == "expensive_coal":
        mine.extraction_cost = 0.10
    new.collect_eat_food()
    surplus = new.energy
    assert new.food == new.num == expected
    assert math.isclose(surplus, 0.23 * expected)
    with patch("agents.random.random", return_value=0.1):
        new.collect_fuel()
    assert new.fuel_needs == 4 * expected
    alive = new in model.agents
    assert alive == (expected > 0 and case != "expensive_coal")
    probability = new.energy / (new.metabo * new.num) if alive else None
    field.step_02()
    assert field.size == field.potential_Food
    rows.append(dict(mode=mode, case=case, before_type=kind, before_size=stock,
                     old_resident=occupied, old_removed=old is not None and old not in model.agents,
                     new_doll=True, after_size=placed, food=new.food, num=new.num, food_surplus=surplus,
                     demand=new.fuel_needs, wood=new.wood, coal=new.coal, coal_ex_cost=mine.extraction_cost,
                     removed_zero_food=expected == 0 and not alive,
                     death_fuel_shortage=expected > 0 and not alive, reproduction_probability=probability,
                     after_stock_update=field.size))
with Path(sys.argv[2]).open("x", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
