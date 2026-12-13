"""Controlled spatial and energy-budget checks."""
import json
import math
import os
import random
import sys
from types import SimpleNamespace

from run import GROUPS, MODEL

sys.path.insert(0,str(MODEL))
os.environ["COAL_ABM_OVERRIDES"] = json.dumps(dict(coal_introduction_mode="coal_only",init_Human=0.0))
from agents import Field, Human, neighbor_mine
from model import FossilModel, params


def field_at(model, pos):
    return next(f for f in model.grid[pos].agents if isinstance(f,Field))


def scenario(group):
    size, positions = GROUPS[group]
    params.mine_position, params.mine_positions, params.mine_count = positions[0],positions,len(positions)
    random.seed(1)
    model = FossilModel(width=size,height=size,seed=1)
    assert not model.grid.torus
    fields = model.agents_by_type[Field]
    assert len(fields)==size**2
    fixed = {f.cell.coordinate:f for f in fields}
    for step in (29,30,31):
        model.step_counter=step
        model.put_mine()
        assert {f.cell.coordinate for f in fields if f.type=="Mine"} == (set() if step==29 else set(positions))
    mines = [fixed[pos] for pos in positions]
    for mine in mines:
        mine.update_attribute()
    assert sum(f.size for f in mines)==params.init_stock_Coal
    assert all(f.extraction_cost==params.ex_cost_Coal for f in mines)
    counts=[]
    for pos in fixed:
        h = SimpleNamespace(cell=model.grid[pos],model=model)
        found = neighbor_mine(h,10)
        expected = {m for m in positions if 0<max(abs(m[0]-pos[0]),abs(m[1]-pos[1]))<=10}
        assert {f.cell.coordinate for f in found}==expected
        assert all(f is fixed[f.cell.coordinate] for f in found)
        if pos not in positions:
            counts.append(len(found))
    assert sum(x>0 for x in counts)==dict(A=440,B=437,C=440,D=1677)[group]
    assert len(model._revision_field_neighbors)==size**2
    return tuple(counts)


a,b,c,d = map(scenario,"ABCD")
assert a==scenario("A") and c==scenario("C")

# Two reachable mines, each with less stock than the household demand.
params.mine_position=(5,5)
params.mine_positions=[(5,5),(15,5),(20,20)]
params.mine_count=3
random.seed(1)
model=FossilModel(seed=1)
model.step_counter=30
model.put_mine()
for pos in params.mine_positions:
    f=field_at(model,pos)
    f.update_attribute()
    f.size=.5
h=Human(model)
h.cell=model.grid[(10,5)]
h.coal_needs=2
h.energy=.03
entries=[]
model.observe_coal_acquisition=lambda *event:entries.append(event)
Human.collect_coal(h)
assert [e[2] for e in entries] in [[(5,5),(15,5)],[(15,5),(5,5)]]
assert math.isclose(sum(e[3] for e in entries),h.coal)
assert math.isclose(sum(e[4]+e[5] for e in entries),.03)
assert all(math.isclose(e[4],e[3]*5*params.tr_cost_Coal) for e in entries)
assert h.energy>=0 and math.isclose(h.coal,.03/(.01+.005*5))
assert field_at(model,(20,20)).size==.5
for positions,count,mode in [
    ([(5,5),(5,5)],2,"coal_only"), ([(5,5),(21,5)],2,"coal_only"),
    ([(5,5),(15,5)],1,"coal_only"), ([(5,5),(15,5)],2,"legacy"),
    ([(6,5),(15,5)],2,"coal_only"),
]:
    params.mine_positions,params.mine_count,params.coal_introduction_mode=positions,count,mode
    try:
        params.resolve_mines(21,21)
    except ValueError:
        continue
    raise AssertionError((positions,count,mode))
print("PASS: configuration, synchronous introduction, stocks, full grid search, grid switching, budget and two-mine accounting")
