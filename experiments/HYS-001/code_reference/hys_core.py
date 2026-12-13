"""HYS intervention; one process per trajectory."""
from dataclasses import asdict
import math
import pickle
import random
import hashlib

CONDITIONS={'HYS-01':(4.0,1.0,.01,.05,.10),'HYS-02':(2.0,.6,.07,.08,.10)}

def settings(condition, group):
    pcf,cr,low,mid,high=CONDITIONS[condition]
    return {'fuel_needs_pc':pcf,'cultivable_rate':cr,'ex_cost_Coal':{'A':low,'B':high,'C':mid}[group]},mid

def switch(agent_params, model_params, target):
    if not math.isfinite(target) or not .01 <= target <= .10:
        raise ValueError('invalid exc')
    if asdict(agent_params)!=asdict(model_params):
        raise RuntimeError('parameter mismatch')
    for p in (agent_params,model_params):
        if p.a_1 != 0 or p.a_0 != p.ex_cost_Coal:
            raise RuntimeError('unexpected cost specification')
    for p in (agent_params,model_params):
        p.a_0=p.ex_cost_Coal=target

def digest(value):
    return hashlib.sha256(pickle.dumps(value,protocol=4)).hexdigest()

def snapshot(model, np):
    # Explicit biological/land state and object identity, not a full object graph.
    from agents import Human, Field
    def cell(a):
        return None if a.cell is None else tuple(a.cell.coordinate)
    humans=[(id(a),a.unique_id,cell(a),a.num,a.doll,a.coal_favor,a.coal_ratio,a.energy,a.coal,a.wood) for a in model.agents_by_type.get(Human,[])]
    fields=[(id(a),a.unique_id,cell(a),a.type,a.cultivable,a.size,a.current_stock,a.cumulative_production,a.extraction_cost,tuple(a.history),tuple(a.coal_history)) for a in model.agents_by_type.get(Field,[])]
    return {'model_id':id(model),'step_counter':model.step_counter,'humans':digest(humans),'fields':digest(fields),'python_rng':digest(random.getstate()),'numpy_rng':digest(np.random.get_state()),'mesa_rng':digest(model.random.getstate()),'mesa_numpy_rng':digest(model.rng.bit_generator.state)}

def extras(model, completed):
    from agents import Human, Field
    from stats import stat_population,stat_annual_coal_production,stat_annual_wood_production
    humans=list(model.agents_by_type.get(Human,[])); fields=list(model.agents_by_type.get(Field,[]))
    coal=stat_annual_coal_production(model); wood=stat_annual_wood_production(model); total=coal+wood
    return {'completed_updates':completed,'population':stat_population(model),'human_count':len(humans),'non_doll_count':sum(not h.doll for h in humans),'forest_count':sum(f.type=='Forest' for f in fields),'farm_count':sum(f.type=='Farm' for f in fields),'coal_procured':coal,'wood_procured':wood,'total_fuel':total,'valid_share':coal/total if total>0 else None}
