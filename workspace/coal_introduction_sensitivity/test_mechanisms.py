"""Controlled checks without a probabilistic requirement on the pilot runs."""
import json
import os
import random

os.environ["COAL_ABM_OVERRIDES"]=json.dumps({"coal_introduction_mode":"coal_only","init_Human":0.0})
from agents import Field, Human
from model import FossilModel, params


def test():
    random.seed(1)
    model=FossilModel(seed=1)
    center=(10,10)
    old=Human(model,model.grid[center])
    old.cultivate()
    resident=Human(model,model.grid[(10,11)])
    resident.cultivate()
    resident.coal_favor=True
    model.step_counter=params.timing_put_mine
    model.put_mine()
    mine=next(f for f in model.grid[center].agents if isinstance(f,Field))
    assert old in model.agents and old.farm is mine
    mine.step_01()
    assert mine.type=="Mine" and mine.size==params.init_stock_Coal
    old.step_01()
    old.step_02()
    assert old not in model.agents and mine.whose is None
    resident.coal_ratio=1
    resident.num=1
    resident.energy=.23
    resident.collect_fuel()
    assert resident.coal>0 and not resident.doll
    resident=Human(model,model.grid[(9,10)])
    mine.step_03()
    assert not resident.doll and not resident.coal_favor
    model.coal_introduction_mode="legacy"
    mine.step_03()
    assert resident.doll and not resident.coal_favor


if __name__=="__main__":
    test()
