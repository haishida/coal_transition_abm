import json
import math
import os
import random
import sys
import warnings
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ["COAL_ABM_OVERRIDES"]='{"init_Human": 0, "fix_initial_food_supply":true, "forest_recovery_rate":0.25}'
from agents import Field, Human, neighbor_forest, params
from model import FossilModel, params as model_params
from params import Params
from forest_observation import ForestObservation, install

tests=[]
cases=[(1,.8,1,1,1),(1,.8,.5,.7,1),(.7,.7,.5,.5,1),(.5,0,.5,1,1),
       (.4,0,.25,.65,1),(0,0,.5,.5,1),(1,1,0,0,1),(.2,.1,0,.1,1),
       (1.5,.9,.25,1.1,2)]
for pre,harvest,rho,expected,maximum in cases:
    model=FossilModel(seed=1)
    field=next(iter(model.agents_by_type[Field]))
    field.potential_Wood=maximum
    field.size=pre-harvest
    params.forest_recovery_rate=rho
    field.grow()
    assert math.isclose(field.size,expected) and 0<=field.size<=maximum
    tests.append(dict(pre=pre,harvest=harvest,rho=rho,maximum=maximum,expected=expected,actual=field.size))
for invalid in (-.01,1.01,float('nan'),float('inf'),None,True,"0.5"):
    os.environ["COAL_ABM_OVERRIDES"]=json.dumps(dict(forest_recovery_rate=invalid))
    try:
        Params()
    except ValueError:
        pass
    else:
        raise AssertionError(invalid)
os.environ["COAL_ABM_OVERRIDES"]="{}"
assert Params().forest_recovery_rate==1 and not Params().fix_initial_food_supply
os.environ["COAL_ABM_OVERRIDES"]='{"forest_recovery_rate":0.5}'
with warnings.catch_warnings(record=True) as emitted:
    assert not Params().fix_initial_food_supply and emitted
params.forest_recovery_rate=.25
random.seed(1)
model=FossilModel(seed=1)
field=next(iter(model.agents_by_type[Field]))
field.type="Farm"
field.whose=None
field.size=.3
field.grow()
field.update_history()
field.farm_into_waste()
assert field.type=="Waste" and field.size==1.
for _ in range(2):
    field.update_attribute()
    field.update_history()
    field.back_to_forest()
assert field.type=="Forest" and field.size==0 and field.pending_forest_fill
field.update_attribute()
assert field.size==0
field.grow()
assert field.size==1 and not field.pending_forest_fill
field.size=.1
field.grow()
assert math.isclose(field.size,.35)
field.type="Waste"
field.size=0
field.history=[2,2]
field.back_to_forest()
field.type="Farm"
assert not field.pending_forest_fill
field.grow()
assert field.size==1
h=Human(model,model.grid[(10,10)])
neighbor=next(f for f in model.agents_by_type[Field] if f.cell.coordinate==(10,11))
neighbor.size=1e-15
assert neighbor in neighbor_forest(h,1)
h.wood_needs=1
h.energy=1
assert h.fuel_production_plan(neighbor)[2]==neighbor.size
neighbor.size=0
assert neighbor not in neighbor_forest(h,1)
h.remove()

# Exercise consecutive real model phases including fuel, death, emplacement and stock updates.
random.seed(1)
model=FossilModel(seed=1)
model.step_counter=30
center=model.grid[(10,10)]
center_field=next(a for a in center.agents if isinstance(a,Field))
center_field.size=.8
for i,cell in enumerate(center.get_neighborhood(1,include_center=False)):
    f=next(a for a in cell.agents if isinstance(a,Field))
    f.type,f.size=("Waste",0.) if i%2 else ("Forest",.1)
    f.potential_Food=1.25
f=next(a for a in model.grid[(1,1)].agents if isinstance(a,Field))
f.type,f.size,f.history="Waste",0.,[2,2]
install()
observer=ForestObservation(.25)
observer.mine_step,observer.mine_position,observer.exist_mine=30,(10,10),True
model.forest_observer=observer
with patch.object(Human, "off_spring", return_value=None):
    model.step()
assert center_field.type=="Mine"
assert len(observer.introduction)==8 and all(x["first_food"]==1.25 for x in observer.introduction)
assert observer.rows[0]["forest_to_farm"]==8
assert math.isclose(observer.rows[0]["outflow"],1.2)
assert observer.rows[0]["first_fill"]==0
assert f.type=="Forest" and f.size==0 and f.pending_forest_fill
with patch.object(Human, "off_spring", return_value=None):
    model.step()
assert f.type=="Forest" and f.size==1
assert observer.rows[1]["first_fill"]>=1
assert all(abs(row["residual"])<=row["tolerance"] for row in observer.rows)
result=dict(formula_cases=tests,invalid_inputs=7,default_and_warning=True,
            transitions_and_small_stock=True,coal_introduction_food=True,
            resource_balance_steps=[abs(row["residual"]) for row in observer.rows])
(Path(__file__).resolve().parents[1]/"unit_results.json").write_text(json.dumps(result,indent=2))
print("PASS",len(tests),"formula cases; boundaries, transitions, food and accounting")
