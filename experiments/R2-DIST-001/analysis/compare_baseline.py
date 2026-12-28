"""Compare the matched A20 grid with the accepted F7-001 A100 results."""
from pathlib import Path
import sys
from validate_production import rows, write

analysis, original = map(Path,sys.argv[1:])
accepted = {(float(r['pcf']),float(r['cr']),float(r['exc'])): r for r in rows(original)}
out = []
for r in rows(analysis/'Experiment_II_Grid_Summary.csv'):
    key = tuple(float(r[k]) for k in ('pcf','cr','exc'))
    full = accepted[key]
    a20 = float(r['A_mean']) if r['A_mean'] else None
    a100 = 100*float(full['coal_share_mean']) if full['coal_share_mean'] else None
    out.append(dict(pcf=key[0],cr=key[1],exc=key[2],A20_n=r['A_n'],A100_n=full['valid_replicates'],
                    A20_mean_percent=a20,A100_mean_percent=a100,
                    A20_minus_A100_pp=a20-a100 if a20 is not None and a100 is not None else None))
assert len(out)==len(accepted)==1000
write(analysis/'A20_vs_A100.csv',out)
