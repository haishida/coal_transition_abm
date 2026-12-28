"""Compute paired outcomes, threshold counts and plot data from validated runs."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev
import argparse

from scipy.stats import t
from validate_production import rows, write

METRICS=('chebyshev','euclidean')
PARAMS=('pcf_index','cr_index','exc_index')
THRESHOLDS=(20,40,60,80)

@lru_cache
def critical(n,family):
    return t.isf(.025/family,n-1)

def stats(values, family=1):
    n=len(values)
    if n==0:
        return 0,'','',''
    avg=mean(values)
    if n==1:
        return 1,avg,'',''
    half=critical(n,family)*stdev(values)/n**.5
    return n,avg,avg-half,avg+half

def paired(groups,label,scale=1,family=1):
    a,b=({int(row['seed']):float(row[label])*scale for row in groups[m]
          if row[label]!=''} for m in METRICS)
    diff=[b[s]-a[s] for s in sorted(a.keys() & b.keys())]
    output={}
    for prefix,series,nfamily in (('A',list(a.values()),family),('B',list(b.values()),family),('B_minus_A',diff,1)):
        output.update({f'{prefix}_{name}':value for name,value in zip(('n','mean','lower','upper'),stats(series,nfamily))})
    output['median_abs_pair_difference']=median(map(abs,diff)) if diff else ''
    output['max_abs_pair_difference']=max(map(abs,diff)) if diff else ''
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    grid=defaultdict(lambda:defaultdict(list))
    representative=defaultdict(lambda:defaultdict(list))
    for row in rows(args.data/'Run_Level_Results.csv'):
        key=tuple(int(row[p]) for p in PARAMS)
        if row['experiment_I']=='1':
            representative[key][row['metric']].append(row)
        if row['experiment_II']=='1':
            grid[key][row['metric']].append(row)
    assert len(grid)==1000 and len(representative)==6
    assert all(len(g[m])==20 for g in grid.values() for m in METRICS)
    assert all(len(g[m])==100 for g in representative.values() for m in METRICS)
    def position(key):
        p,c,e=key
        return dict(pcf=p/2,cr=c/10,exc=e/100)
    gridout=[]
    for key,group in sorted(grid.items()):
        r=dict(**position(key),**paired(group,'coal_share',100,2000))
        for m in ('A','B'):
            r[f'{m}_undefined_runs']=20-r[f'{m}_n']
        gridout.append(r)
    rep=[dict(**position(key),outcome=m,**paired(group,m,100 if m=='coal_share' else 1))
         for key,group in sorted(representative.items()) for m in ('coal_share','population','farm','forest','wood','coal')]
    space=defaultdict(lambda:defaultdict(list))
    for row in rows(args.data/'Spatial_Band_Results.csv'):
        key=tuple(int(row[p]) for p in (*PARAMS,'radius'))
        space[key][row['metric']].append(row)
    spatial=[dict(**position(key[:3]),radius=key[3],outcome=m,**paired(group,m,100 if m=='P_mean' else 1))
             for key,group in sorted(space.items()) for m in ('P_mean','N_mean','M_mean')]
    thresholds=[]
    for pcf,threshold in product((i/2 for i in range(1,11)),THRESHOLDS):
        cell=[r for r in gridout if r['pcf']==pcf]
        out=dict(pcf=pcf,threshold_percent=threshold,total_grid_points=len(cell))
        for m in ('A','B'):
            known=[r for r in cell if r[f'{m}_mean']!='']
            ci=[r for r in known if r[f'{m}_lower']!='']
            count=sum(r[f'{m}_mean']>=threshold for r in known)
            out.update({f'{m}_qualifying':count,f'{m}_percent_of_defined':100*count/len(known) if known else '',
                        f'{m}_lower_count':sum(r[f'{m}_lower']>=threshold for r in ci),
                        f'{m}_upper_count':sum(r[f'{m}_upper']>=threshold for r in ci)+len(known)-len(ci),
                        f'{m}_undefined_conditions':len(cell)-len(known),f'{m}_defined_without_interval':len(known)-len(ci)})
        thresholds.append(out)
    args.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('Experiment_II_Grid_Summary',gridout),('Experiment_I_Summary',rep),
                      ('Spatial_Band_Summary',spatial),('Threshold_Counts_by_PCF',thresholds)]:
        write(args.output/(name+'.csv'),data)

if __name__=='__main__':
    main()
