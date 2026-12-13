"""Controlled branch and farmland fixtures, isolated from production workers."""
import os
import random
import sys
from unittest.mock import patch

from run import MODEL

sys.path.insert(0, str(MODEL))
os.environ["COAL_ABM_OVERRIDES"] = '{"init_Human":0,"coal_introduction_mode":"coal_only"}'
from agents import Field, Human
from model import FossilModel
from params import Params


def fixture(types, occupied=()):
    model = FossilModel(width=3, height=3, seed=1)
    fields = {a.cell.coordinate: a for a in model.agents_by_type[Field]}
    for pos, field in fields.items():
        field.type = types.get(pos, "Desert")
        field.cultivable = field.type == "Forest"
    parent = Human(model, fields[0, 0].cell)
    parent.energy = parent.num = 1
    for pos in occupied:
        other = Human(model, fields[pos].cell)
        other.cultivate()
        other.energy = 0.5
    return model, parent, fields


forest, vacant, occupied = (0, 1), (1, 1), (1, 0)
model, h, fields = fixture({forest:"Forest", occupied:"Farm"}, (occupied,))
model.farmland_cap = 2
with patch("random.random", return_value=0):
    h.off_spring()
assert fields[forest].type == "Farm" and model.farmland_count() == 2
# Once the last slot is filled, a second eligible forest cannot be chosen.
next_forest = fields[1, 1]
next_forest.type, next_forest.cultivable = "Forest", True
with patch("random.choice", side_effect=AssertionError("unexpected forest draw")):
    h.set_target_cell()
assert h.target_cell.coordinate == forest  # zero-energy newborn is weakest
fields[forest].type = "Waste"
assert not model.farmland_full()
fields[forest].history = [2, 2]
fields[forest].back_to_forest()
assert fields[forest].type == "Forest" and fields[forest].cultivable
h.set_target_cell()
assert h.target_cell.coordinate in (forest, (1, 1))
fields[occupied].type = "Mine"
assert model.farmland_count() == 0 and not model.farmland_full()

model, h, fields = fixture({forest:"Forest", vacant:"Farm", occupied:"Farm"}, (occupied,))
model.farmland_cap = model.farmland_count()
h.set_target_cell()
assert h.target_cell.coordinate == vacant
fields[vacant].type = "Desert"
model.farmland_cap = model.farmland_count()
with patch("random.choice", side_effect=AssertionError("unexpected forest draw")), patch("random.random", side_effect=[0, 0, 0.9]):
    h.off_spring()
assert fields[occupied].whose is not None and fields[occupied].whose.energy == 0
assert model.farmland_count() == 1 and fields[forest].type == "Forest"

model, h, fields = fixture({forest:"Forest"})
model.farmland_cap = 0
with patch("random.choice", side_effect=AssertionError("unexpected forest draw")):
    h.set_target_cell()
assert h.target_cell is None
try:
    fields[forest].type = "Farm"
except RuntimeError:
    pass
else:
    raise AssertionError("direct over-cap conversion permitted")
assert fields[forest].type == "Forest"

# With adequate capacity, beta consumes the same draws and selects the same forest.
model.farmland_cap = None
random.seed(42)
h.set_target_cell()
selected = h.target_cell.coordinate, random.getstate()
model.farmland_cap = 10
random.seed(42)
h.set_target_cell()
assert selected == (h.target_cell.coordinate, random.getstate())
# Mutation and shortage behavior remain reachable with no Mine.
with patch("random.random", return_value=0), patch("random.choice", side_effect=lambda seq:seq[0]):
    h.off_spring()
child = fields[forest].whose
assert child.coal_favor
child.num, child.energy, child.coal_ratio = 1, 1, 1
with patch("random.random", return_value=0):
    child.collect_fuel()
assert child not in model.agents and child.coal == 0 and child.coal_needs > 0

for setting in ({"coal_introduction_mode":"broken"}, {"farmland_cap_mode":"broken"},
                {"coal_introduction_mode":"legacy","farmland_cap_mode":"pre_introduction"},
                {"coal_introduction_mode":"coal_only","farmland_cap_mode":"pre_introduction","exist_mine":False}):
    import json
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(setting)
    try:
        Params()
    except ValueError:
        continue
    raise AssertionError(setting)
print("beta fixtures and parameter validation PASS")
