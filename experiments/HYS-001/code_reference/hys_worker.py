"""Standalone validation worker; no scheduler submission capability."""
import argparse,csv,json,os,random,sys,time,hashlib
from pathlib import Path
from dataclasses import asdict
from hys_core import settings,switch,snapshot,extras

def main():
    p=argparse.ArgumentParser(); p.add_argument('--condition',choices=['HYS-01','HYS-02'],required=True); p.add_argument('--group',choices=['A','B','C'],required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--steps',type=int,default=6400); p.add_argument('--switch-at',type=int,default=1600); p.add_argument('--output',type=Path,required=True); p.add_argument('--reference',type=Path,required=True); p.add_argument('--fixed',action='store_true'); a=p.parse_args()
    if not 1<=a.seed<=100 or not 1<=a.switch_at<a.steps<=6400: p.error('invalid seed or horizon')
    params,target=settings(a.condition,a.group); initial=params['ex_cost_Coal']; os.environ['COAL_ABM_OVERRIDES']=json.dumps(params,sort_keys=True,allow_nan=False)
    source=Path(__file__).resolve().parent/'source'; sys.dont_write_bytecode=True; sys.path.insert(0,str(source))
    import numpy as np
    from model import FossilModel
    import model as mm, agents as am
    for mod in (mm,am):
        if Path(mod.__file__).resolve()!=source/(mod.__name__+'.py'): raise RuntimeError('wrong source')
    if asdict(mm.params)!=asdict(am.params) or any(getattr(mm.params,k)!=v for k,v in params.items()): raise RuntimeError('unexpected parameters')
    reference=a.reference.read_bytes().splitlines(keepends=True)
    if len(reference)<a.steps+2: raise RuntimeError('reference too short')
    a.output.mkdir(parents=True,exist_ok=False)
    random.seed(a.seed); np.random.seed(a.seed); m=FossilModel(seed=a.seed)
    rows=[extras(m,0)]; audit=None; start=time.perf_counter()
    for completed in range(a.steps):
        if completed==a.switch_at:
            before=snapshot(m,np); old=asdict(am.params)
            switch(am.params,mm.params,initial if a.fixed else target)
            after=snapshot(m,np); new=asdict(am.params)
            if before!=after: raise RuntimeError('state changed during switch')
            if any(old[k]!=new[k] for k in old if k not in ('a_0','ex_cost_Coal')): raise RuntimeError('unintended parameter change')
            audit={'before':before,'after':after,'old':old,'new':new}
        m.step(); rows.append(extras(m,completed+1))
        if completed>=a.switch_at:
            mines=[f for f in m.agents_by_type.get(am.Field,[]) if f.type=='Mine']
            if not mines or any(f.extraction_cost!=(initial if a.fixed else target) for f in mines): raise RuntimeError('mine cost not applied')
    if m.step_counter!=a.steps or len(m.df)!=a.steps+1: raise RuntimeError('wrong row count')
    with (a.output/'standard.csv').open('x',encoding='utf-8',newline='') as f: m.df.to_csv(f,index=False)
    actual=(a.output/'standard.csv').read_bytes().splitlines(keepends=True)
    count=a.steps+2 if a.fixed or a.group=='C' else a.switch_at+2
    if actual[:count]!=reference[:count]: raise RuntimeError('reference CSV mismatch')
    with (a.output/'extras.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (a.output/'audit.json').open('x') as f: json.dump({'status':'PASS','condition':a.condition,'group':a.group,'seed':a.seed,'steps':a.steps,'switch_at':a.switch_at,'fixed':a.fixed,'compared_csv_lines':count,'reference_sha256':hashlib.sha256(a.reference.read_bytes()).hexdigest(),'audit':audit,'seconds':time.perf_counter()-start},f,indent=2)
    print('PASS',a.output)
if __name__=='__main__': main()
