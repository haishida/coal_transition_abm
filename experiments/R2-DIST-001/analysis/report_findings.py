"""Write quantitative findings for the tower report from validated tables."""
from pathlib import Path
from statistics import mean, median
import sys

from validate_production import rows, write

def f(value):
    return f'{float(value):.2f}' if value!='' else '未定義'

d=Path(sys.argv[1])
grid=rows(d/'Experiment_II_Grid_Summary.csv')
comparison=rows(d/'A20_vs_A100.csv')
threshold=rows(d/'Threshold_Counts_by_PCF.csv')
rep=[r for r in rows(d/'Experiment_I_Summary.csv') if r['outcome']=='coal_share']
deltas=[float(r['B_minus_A_mean']) for r in grid if r['B_minus_A_mean']!='']
baseline=[float(r['A20_minus_A100_pp']) for r in comparison if r['A20_minus_A100_pp']!='']
print('## 結果')
print('\n### 実験Ⅰ\n')
print('| pcf | cr | exc | A (%) | B (%) | 対応差 (pp) | 95%区間 (pp) | 対応n |')
print('|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in rep:
    print(f"| {r['pcf']} | {r['cr']} | {r['exc']} | {f(r['A_mean'])} | {f(r['B_mean'])} | {f(r['B_minus_A_mean'])} | {f(r['B_minus_A_lower'])} ～ {f(r['B_minus_A_upper'])} | {r['B_minus_A_n']} |")
print('\n### 実験Ⅱ\n')
if deltas:
    print(f'- 条件別のB−A対応差は、定義済み{len(deltas):,}条件で平均 {mean(deltas):.2f} pp、中央値 {median(deltas):.2f} pp、範囲 {min(deltas):.2f} ～ {max(deltas):.2f} pp。絶対差の中央値は {median(map(abs,deltas)):.2f} pp。')
if baseline:
    print(f'- Aの20反復と既存の100反復を条件別に照合。差の平均は {mean(baseline):.2f} pp、絶対差の中央値と最大値は {median(map(abs,baseline)):.2f} pp、{max(map(abs,baseline)):.2f} pp。')
for m in ('A','B'):
    values=[r for r in threshold if r['threshold_percent']=='80']
    maximum=max(int(r[f'{m}_qualifying']) for r in values)
    peaks='、'.join(r['pcf'] for r in values if int(r[f'{m}_qualifying'])==maximum)
    print(f'- {m}の80%閾値以上の条件数は pcf={peaks} で最大 {maximum}/100。pcf=0.5では {values[0][f"{m}_qualifying"]}/100、pcf=5.0では {values[-1][f"{m}_qualifying"]}/100。')
transitions=[]
for r in grid:
    if not r['A_mean'] or not r['B_mean']:
        continue
    a,b=map(float,(r['A_mean'],r['B_mean']))
    if (a>=80)!=(b>=80):
        transitions.append({k:r[k] for k in ('pcf','cr','exc','A_mean','B_mean')} | {'change':'up' if b>=80 else 'down'})
up=sum(r['change']=='up' for r in transitions)
print(f'- 80%閾値を上回る側への移行は {up} 条件、下回る側への移行は {len(transitions)-up} 条件。条件ごとの座標と平均値を `Threshold_80_Transitions.csv` に収録。')
if transitions:
    write(d/'Threshold_80_Transitions.csv',transitions)
else:
    (d/'Threshold_80_Transitions.csv').write_text('pcf,cr,exc,A_mean,B_mean,change\n')
print('\nAはチェビシェフ、Bはユークリッド。閾値分類は条件平均に基づく。区間と比較はシミュレーション反復の不確実性を示す。')
