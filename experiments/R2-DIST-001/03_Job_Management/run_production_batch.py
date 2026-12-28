"""Run a single validated production batch on an allocated node."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('batch',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--workers',type=int,required=True)
a=p.parse_args()
source=Path(__file__).resolve().parents[1]/'01_Code_and_Environment/run_distance.py'
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
def run(r):
    keys=[r[k] for k in ('metric','pcf_index','cr_index','exc_index','seed')]
    dest=a.output/'_'.join(keys)
    assert r['plan']=='new'
    if dest.exists():
        record=json.loads((dest/'run.json').read_text())
        assert record['metric']==keys[0] and record['steps']==800 and str(record['designated_seed'])==keys[4]
        assert all(str(record[k])==r[k] for k in ('pcf_index','cr_index','exc_index'))
        assert record['spatial']==(r['spatial']=='1')
        assert set(record['sha256'])==({'model.csv','measurement.csv','spatial.csv'} if record['spatial'] else {'model.csv','measurement.csv'})
        assert all(sha256((dest/name).read_bytes()).hexdigest()==expected for name,expected in record['sha256'].items())
        return
    spatial=['--spatial'] if r['spatial']=='1' else []
    subprocess.run([sys.executable,str(source),*keys,str(dest),*spatial],check=True,env=env)
with a.batch.open() as f:
    rows=list(csv.DictReader(f))
with ThreadPoolExecutor(max_workers=a.workers) as pool:
    for _ in pool.map(run,rows):
        pass
