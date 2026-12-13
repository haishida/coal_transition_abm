"""Validate and run the approved T7 task matrix. Resume from verified outputs."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MODEL=ROOT/'Coal_Transition_ABM_Revision_v0_4_forest_regeneration'
ORIGINAL=MODEL/'forest_regeneration_validation'
AUDIT=ROOT/'spatial_robustness_audit'
CONDITIONS=('food_03','food_06','food_09')
LAND=['forest','farm','waste','mine','desert']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def csv_out(name, rows):
    with (HERE/name).open('w',newline='') as stream:
        if rows:
            fields=list(dict.fromkeys(key for row in rows for key in row))
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def log(message):
    line=f'{stamp()} {message}'
    print(line,flush=True)
    with (HERE/'execution.log').open('a') as f:
        f.write(line+'\n')

def rel(path):
    return str(path.relative_to(ROOT))

def base_path(condition,seed):
    return ORIGINAL/'replicates'/condition/'1.00'/f'{seed:02}'

def verify_outputs(path, meta):
    manifest=meta['output_sha256']
    assert {'model.csv'} <= set(manifest)
    for name,digest in manifest.items():
        assert sha(path/name)==digest,(path,name)

def original_settings():
    archived=load(ORIGINAL/'pilot_experiment_metadata.json')
    for f in ('agents.py','model.py','params.py','stats.py','forest_observation.py',
              'forest_regeneration_validation/pilot_conditions.csv',
              'forest_regeneration_validation/scripts/forest_worker.py'):
        assert sha(MODEL/f)==archived['sources_sha256'][f],f
    source={r['experiment']:r for r in read(ORIGINAL/'pilot_conditions.csv')}
    plans={(r['group'],r['condition']):r for r in read(AUDIT/'proposed_experiment_conditions.csv')}
    settings={}
    provenance=[]
    for c in CONDITIONS:
        for seed in range(1,21):
            path=base_path(c,seed)
            meta=load(path/'run.json')
            q=meta['parameters']
            assert meta['status']=='complete' and meta['observed'] and meta['steps']==800
            assert all(meta[k]==seed for k in ('seed','python_seed','numpy_seed','mesa_seed'))
            assert meta['manifest']==archived['manifest']
            assert all(q[k]==float(source[c][k]) for k in ('fuel_needs_pc','cultivable_rate','ex_cost_Coal'))
            assert all(q[k]==value for k,value in dict(width=21,height=21,mine_position=[10,10],
                neighbor_radius=10,target_area=2,forest_recovery_rate=1,fix_initial_food_supply=True,
                bmr=.75,ex_cost_Food=.02,metabo=1,eta_Human=1,mutant_rate=.05,timing_put_mine=30,
                uncultivable_range=0,exist_mine=True).items())
            assert settings.setdefault(c,q)==q
            verify_outputs(path,meta)
            assert len(read(path/'forest.csv'))==800
            provenance.append(dict(group='baseline',condition=c,seed=seed,source='v0.4 legacy',path=rel(path),
                                   run_sha256=sha(path/'run.json'),manifest=meta['manifest'],**meta['output_sha256']))
    full={}
    for group in ('baseline','B1','C1'):
        for c in CONDITIONS:
            plan=plans[group,c]
            coords=json.loads(plan['mine_coordinates_axis0_axis1'])[0]
            full[group,c]={**settings[c],'mine_position':coords,'neighbor_radius':int(plan['neighbor_radius'])}
            keys={k for k in settings[c] if settings[c][k]!=full[group,c][k]}
            assert keys=={'baseline':set(),'B1':{'mine_position'},'C1':{'neighbor_radius'}}[group]
    csv_out('reused_replicates.csv',provenance)
    return full

def generate(full):
    validation=[]
    parallel=[]
    pilot=[]
    bench=[]
    def task(stage,group,c,seed,p,observed=True,variant=''):
        return dict(stage=stage,group=group,condition=c,seed=seed,parameters=p,
                    steps=800,observed=observed,variant=variant)
    for (group,c),q in full.items():
        if group=='baseline' or c=='food_09':
            validation.extend(task('validation',group,c,1,q,on,'on' if on else 'off') for on in (True,False))
        if group!='baseline':
            if c=='food_09':
                parallel.append(task('validation',group,c,1,q,True,'parallel'))
            pilot.extend(task('replicates',group,c,s,q) for s in range(1,21))
    for row in read(AUDIT/'proposed_benchmark_conditions.csv'):
        c=row['condition']
        w,h,r=map(int,(row['width'],row['height'],row['neighbor_radius']))
        q=dict(full['baseline',c],width=w,height=h,neighbor_radius=r,mine_position=json.loads(row['mine_position']))
        assert row['steps']=='800' and row['workers']=='1' and row['observation']=='ON'
        bench.append(task('benchmark',f'{w}_R{r}',c,int(row['seed']),q))
    assert tuple(map(len,(validation,parallel,pilot,bench)))==(10,2,120,6)
    return validation,parallel,pilot,bench

def path_for(task):
    path=HERE/task['stage']/task['group']/task['condition']/f"{task['seed']:02d}"
    return path/task['variant'] if task['variant'] else path

def execute(task, manifest, lock_fd):
    path=path_for(task)
    if path.exists():
        m=load(path/'run.json')
        assert m['task']==task and m['manifest']==manifest and m['status']=='complete'
        verify_outputs(path,m)
        return m
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1')
    log(f"START {rel(path)}")
    result=subprocess.run([sys.executable,str(HERE/'worker.py'),str(MODEL),json.dumps(task),
                           str(path),manifest],env=env,pass_fds=(lock_fd,),capture_output=True,text=True)
    if result.returncode:
        log(f'FAIL {rel(path)} {result.stderr}')
        raise RuntimeError(f'worker exited {result.returncode}: {path}')
    log(f"COMPLETE {rel(path)}")
    return load(path/'run.json')

def validate(validation,parallel):
    all_m={(t['group'],t['condition'],t['variant']):load(path_for(t)/'run.json')
           for t in validation+parallel}
    rows=[]
    for task in validation+parallel:
        g,c,v=(task[k] for k in ('group','condition','variant'))
        m=all_m[g,c,v]
        observed=all_m[g,c,'on']
        checks=['parameter and geometry assertions','fuel transport and radius-2 birth neighborhood',
                'mine coordinate at Step 30']
        assert m['output_sha256']['model.csv']==observed['output_sha256']['model.csv']
        checks.append('model.csv identical ON/OFF')
        assert m['checks']==observed['checks']
        if g=='baseline':
            archived=load(base_path(c,1)/'run.json')['output_sha256']
            assert all(archived[k]==s for k,s in m['output_sha256'].items())
            checks.append('archived v0.4 output bytes match')
        else:
            baseline=all_m['baseline',c,'on']['checks']
            assert m['checks']['initial']==baseline['initial']
            checks.append('initial state and RNG match baseline')
            if g=='B1':
                assert m['checks']['pre_mine']==baseline['pre_mine']
                checks.append('Steps 0–29 state and RNG match baseline')
        if task['observed']:
            path=path_for(task)
            event=read(path/'introduction.csv')
            x,y=task['parameters']['mine_position']
            assert len(event)==8 and {(int(e['x']),int(e['y'])) for e in event}=={
                (i,j) for i in range(x-1,x+2) for j in range(y-1,y+2) if (i,j)!=(x,y)}
            rows_model=read(path/'forest.csv')
            assert len(rows_model)==800 and all(sum(int(r[k]) for k in LAND)==441
                and abs(float(r['residual']))<=float(r['tolerance']) for r in rows_model)
            checks.append('8 new doll cells; land and wood balances pass')
        if v=='parallel':
            assert m['output_sha256']==observed['output_sha256']
            checks.append('serial vs two subprocesses: all CSV bytes match')
        rows.append(dict(group=g,condition=c,seed=1,variant=v,status='pass',checks=' | '.join(checks),
                         output_path=rel(path_for(task))))
    csv_out('validation_results.csv',rows)
    log('VALIDATION PASSED 12/12')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=2)
    args=parser.parse_args()
    with (HERE/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('T7 Phase 1 already running')
        files=sorted(MODEL.glob('*.py'))+[MODEL/'requirements.txt']
        files+=[ROOT/f for f in ('AGENTS.md','RESEARCH_STATUS.md','HANDOVER.md','EXPERIMENT_HISTORY.md')]
        source_hashes={rel(f):sha(f) for f in files}
        frozen=HERE/'source_sha256_before.json'
        if not frozen.exists():
            frozen.write_text(json.dumps(source_hashes,indent=2)+'\n')
        assert load(frozen)==source_hashes
        full=original_settings()
        validation,parallel,pilot,bench=generate(full)
        provenance=dict(model_sha256={k:v for k,v in source_hashes.items() if k.startswith(MODEL.name+'/')},
                        worker_sha256=sha(HERE/'worker.py'),python=sys.version,executable=sys.executable,
                        platform=platform.platform(),machine=platform.machine(),cpu_count=os.cpu_count(),
                        libraries={k:importlib.metadata.version(k) for k in ('mesa','numpy','pandas','scipy','matplotlib')})
        manifest=hashlib.sha256(json.dumps(provenance,sort_keys=True).encode()).hexdigest()
        metadata_path=HERE/'execution_metadata.json'
        if metadata_path.exists():
            metadata=load(metadata_path)
            assert metadata['manifest']==manifest,'Resume with the original Python and worker'
        else:
            hardware=subprocess.run(['/usr/sbin/sysctl','-n','hw.model','machdep.cpu.brand_string','hw.memsize'],
                                    capture_output=True,text=True).stdout.strip().splitlines()
            metadata=dict(provenance,manifest=manifest,started_utc=stamp(),hardware=hardware)
        metadata.update(status='running',workers=args.workers,benchmark_workers=1,
                        parallel_work_status='T2 saved execution log shows PILOT COMPLETE before launch; process listing blocked by sandbox')
        metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
        log(f'DRIVER START workers={args.workers}')
        csv_out('experiment_conditions.csv',[dict(group=g,condition=c,steps=800,evaluation_start=600,
            evaluation_end=799,seed_start=1,seed_end=20,mode='legacy',procurement='wood_first',
            reassign_cultivable=False,**q) for (g,c),q in full.items()])
        csv_out('effective_parameters.csv',[dict(group=g,condition=c,**q) for (g,c),q in full.items()]+
                [dict(group=t['group'],condition=t['condition'],**t['parameters']) for t in bench])
        for t in validation:
            execute(t,manifest,lock.fileno())
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda t:execute(t,manifest,lock.fileno()),parallel))
        validate(validation,parallel)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda t:execute(t,manifest,lock.fileno()),pilot))
        log('PILOT COMPLETE 120/120')
        for t in bench:
            execute(t,manifest,lock.fileno())
        log('BENCHMARK COMPLETE 6/6')
        after={rel(f):sha(f) for f in files}
        csv_out('source_sha256_before_after.csv',[dict(path=k,before=h,after=after[k],equal=h==after[k])
                                                  for k,h in source_hashes.items()])
        assert after==source_hashes
        metadata.setdefault('ended_utc',stamp())
        metadata.update(status='complete',pilot_complete=120,validation_complete=12,benchmark_complete=6)
        metadata_path.write_text(json.dumps(metadata,indent=2)+'\n')
        subprocess.run([sys.executable,'-B',str(HERE/'analyze.py')],check=True)
        log('ANALYSIS AND PACKAGE COMPLETE')

if __name__=='__main__':
    main()
