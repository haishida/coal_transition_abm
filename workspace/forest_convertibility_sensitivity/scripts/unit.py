"""Focused checks of the restoration branch and the existing mine override."""
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path.cwd()))
os.environ["COAL_ABM_OVERRIDES"] = '{"init_Human": 0, "fix_initial_food_supply": true}'

from agents import Field, Human
from model import FossilModel, params


class CountingRandom(random.Random):
    draws = 0

    def random(self):
        self.draws += 1
        return super().random()


model = FossilModel(width=3, height=3, seed=123)
field = next(iter(model.agents_by_type[Field]))
stream = CountingRandom(6437)


def set_case(mode, rate, stream):
    model.regeneration_mode = mode
    model.cultivable_rate = rate
    model.regeneration_random = stream


def restore(field, suitable):
    field.type = "Waste"
    field.cultivable = suitable
    field.history = [2, 2]
    field.size = 0.25
    field.back_to_forest()
    assert field.type == "Forest" and field.pending_forest_fill and field.size == 0.25
    return field.cultivable


set_case("legacy", .5, stream)
global_state = random.getstate()
mesa_state = model.random.getstate()
assert restore(field, True) is True and restore(field, False) is False
assert stream.draws == 0
set_case("probabilistic", .37, stream)
field.type = "Waste"
field.history = [0, 2]
field.cultivable = True
field.back_to_forest()
assert field.type == "Waste" and field.cultivable and stream.draws == 0
n = 10000
hits = sum(restore(field, True) for _ in range(n))
assert stream.draws == n
field.back_to_forest()
assert stream.draws == n
z = (hits - n * .37) / math.sqrt(n * .37 * (1 - .37))
assert abs(z) < 4.0
print(f"Bernoulli cr=.37, events={n}, successes={hits}, z={z:.3f}")

set_case("probabilistic", 0, None)
assert restore(field, True) is False
person = Human(model, field.cell)
person.cultivate()
assert person.farm is None and field.type == "Forest"
person.remove()
set_case("probabilistic", 1, None)
assert restore(field, False) is True
assert random.getstate() == global_state and model.random.getstate() == mesa_state
field.grow()
assert field.size == field.potential_Wood and not field.pending_forest_fill
set_case("probabilistic", 0, None)
for patch in model.agents_by_type[Field]:
    patch.cultivable = False
model.mine_position = [(1, 1)]
model.step_counter = params.timing_put_mine
model.put_mine_with_agents()
for patch in model.agents_by_type[Field]:
    assert (patch.type, patch.cultivable) == (
        ("Mine", False) if patch.cell.coordinate == (1, 1) else ("Farm", True))
assert sum(h.doll and h.coal_favor and h.farm.size == h.farm.potential_Food
           for h in model.agents_by_type[Human]) == 8
print("PASS legacy / actual restoration only / endpoints / cultivation exclusion / mine override")
