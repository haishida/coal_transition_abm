"""Controlled procurement tests using the actual Human methods and simple fields."""
from math import isclose
from types import SimpleNamespace
from unittest.mock import patch

import agents

H=agents.Human

class Subject:
    collect_fuel = H.collect_fuel
    update_fuel_demand = H.update_fuel_demand
    collect_wood = H.collect_wood
    collect_coal = H.collect_coal
    fuel_production_plan = H.fuel_production_plan
    fuel_cost = H.fuel_cost
    dead_or_alive = H.dead_or_alive

    def __init__(self, flag, ratio):
        self.num = 1
        self.fuel_needs_pc = 4
        self.coal_favor = flag
        self.coal_ratio = ratio
        self.energy = .23
        self.wood = self.coal = 0
        self.cell = SimpleNamespace(coordinate=(0,0))
        self.farm = None
        self.removed = False

    def remove(self):
        self.removed = True


def check(order, flag, ratio, expected, support=True):
    agents.params.fuel_collection_order=order
    h=Subject(flag,ratio)
    woods=[SimpleNamespace(type="Forest",size=1.,cell=SimpleNamespace(coordinate=(8,i)),
                           transportation_cost=.01,extraction_cost=.01) for i in range(3)]
    mine=SimpleNamespace(type="Mine",size=12.,cell=SimpleNamespace(coordinate=(5,0)),
                         transportation_cost=.005,extraction_cost=.05)
    with patch.object(agents,"neighbor_forest",lambda *_:[f for f in woods if f.size>0]), \
         patch.object(agents,"neighbor_mine",lambda *_:[mine] if support and mine.size>0 else []), \
         patch.object(agents.random,"random",return_value=.35):
        h.collect_fuel()
    assert (h.wood_needs,h.coal_needs)==(4*(1-ratio),4*ratio) if flag else (h.wood_needs,h.coal_needs)==(4,0)
    assert all(isclose(x,y,abs_tol=1e-12) for x,y in zip((h.wood,h.coal),expected))
    assert isclose(h.wood,3-sum(f.size for f in woods),abs_tol=1e-12)
    assert isclose(h.coal,12-mine.size,abs_tol=1e-12)
    assert min(f.size for f in woods)>=0 and mine.size>=0
    assert isclose(h.energy,.23-h.wood*.09-h.coal*.075,abs_tol=1e-12) and h.energy>=-1e-12
    assert h.removed == ((4-sum(expected))/4>.35)
    print(order,flag,ratio,h.wood,h.coal,h.energy,h.removed,flush=True)


check("wood_first",True,.25,(.23/.09,0))
check("coal_first",True,.25,(.155/.09,1))
check("coal_first",False,0,(.23/.09,0))
check("wood_first",True,1,(0,.23/.075))
check("coal_first",True,.75,(1,0),support=False)
