"""Validate one archived R2-DIST-001 run and calculate the saved outcomes."""
import csv
from hashlib import sha256
import io
import json
import math
from statistics import mean

FIELDS = ('metric','pcf_index','cr_index','exc_index','seed')
COLUMNS = 'Step Population Annual_coal_production Coal_share Coal_favor_share Average_coal_ratio Average_coal_cost Average_wood_cost Average_coal_mileage Average_wood_mileage Cumulative_coal_production Coal_extraction_cost'.split()

def rows(file):
    with file.open(newline='') as stream:
        return list(csv.DictReader(stream))

def write(file, records):
    with file.open('x', newline='') as stream:
        w = csv.DictWriter(stream, records[0].keys())
        w.writeheader()
        w.writerows(records)

def digest(data):
    return sha256(data).hexdigest()

def key(row):
    return '_'.join(row[k] for k in FIELDS)

def numbers(data, header, steps):
    records = csv.reader(io.StringIO(data.decode()))
    assert next(records) == header
    values = [list(map(float, line)) for line in records]
    assert [r[0] for r in values] == steps
    assert all(len(r) == len(header) and all(map(math.isfinite,r)) for r in values)
    return values

def validate_run(path, row, defaults):
    settings_data = (path/'run.json').read_bytes()
    details = json.loads(settings_data)
    seed = int(row['seed'])
    for label in ('designated_seed','python_seed','numpy_seed','mesa_seed'):
        assert details[label] == seed
    assert details['metric'] == row['metric'] and details['source'] == 'distance'
    assert details['steps'] == 800 and details['spatial'] == (row['spatial']=='1')
    p,c,e = (int(row[k]) for k in FIELDS[1:4])
    assert [details[k] for k in FIELDS[1:4]] == [p,c,e]
    assert details['settings'] == dict(defaults, fuel_needs_pc=p/2, cultivable_rate=c/10, ex_cost_Coal=e/100, a_0=e/100)
    assert math.isfinite(details['wall_seconds']) and details['wall_seconds']>0
    files = {'model.csv','measurement.csv'}
    if details['spatial']:
        files.add('spatial.csv')
    assert {f.name for f in path.iterdir()} == files | {'run.json'}
    assert files == set(details['sha256'])
    data = {name:(path/name).read_bytes() for name in files}
    assert all(digest(data[name]) == details['sha256'][name] for name in files)
    standard = numbers(data['model.csv'], COLUMNS, [0,*range(800)])
    assert all(r[1]>=0 and r[2]>=0 and 0<=r[3]<=1 for r in standard)
    assert all(r[-1] == (0 if i<=30 else e/100) for i,r in enumerate(standard))
    shares, wood, coal, farms, forests = [], [], [], [], []
    evaluation = csv.reader(io.StringIO(data['measurement.csv'].decode()))
    assert next(evaluation) == ['Step','Wood','Coal','Coal_share','Farm_cells','Forest_cells']
    count = 0
    for i, record in enumerate(evaluation, 600):
        step,w,q,s,farm,forest = record
        w,q = float(w),float(q)
        farm,forest = int(farm),int(forest)
        ref = standard[i+1]
        assert int(step)==i and 600<=i<=799
        assert w>=0 and q>=0 and math.isfinite(w+q) and q==ref[2]
        assert min(farm,forest)>=0 and farm+forest<=441
        if w+q>0:
            val = float(s)
            assert val == q/(w+q) == ref[3]
            shares.append(val)
        else:
            assert s=='' and ref[3]==0
        wood.append(w); coal.append(q); farms.append(farm); forests.append(forest)
        count += 1
    assert count == 200
    spatial = []
    if details['spatial']:
        raw_spatial = csv.reader(io.StringIO(data['spatial.csv'].decode()))
        assert next(raw_spatial) == ['Step','radius','N','M','P']
        by_radius = {k:[] for k in range(2,11)}
        count = 0
        for i,(step,r,n,m,prop) in enumerate(raw_spatial):
            r,n,m = int(r),int(n),int(m)
            assert (int(step),r)==(600+i//9,2+i%9) and 0<=m<=n<=8*r
            assert (float(prop)==m/n) if n else (prop=='')
            by_radius[r].append((n,m))
            count += 1
        assert count==1800
        for radius, entries in by_radius.items():
            fractions=[m/n for n,m in entries if n]
            spatial.append(dict(radius=radius,N_mean=mean(n for n,_ in entries),
                                M_mean=mean(m for _,m in entries),P_mean=mean(fractions) if fractions else '',
                                defined_steps=len(fractions),undefined_steps=200-len(fractions)))
    summary=dict(defined_steps=len(shares),undefined_steps=200-len(shares),
                 coal_share=mean(shares) if shares else '',population=mean(r[1] for r in standard[601:]),
                 zero_population_steps=sum(r[1]==0 for r in standard[601:]),
                 wood=mean(wood),coal=mean(coal),farm=mean(farms),forest=mean(forests))
    return summary,spatial,digest(settings_data),details['sha256']['model.csv']
