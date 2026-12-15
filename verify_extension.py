"""Audit the archived profiling folds and AVS traces. Run from any directory."""
from pathlib import Path
import csv,sys,subprocess
from statistics import mean
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
rows=read('data/profile_folds.csv')
scenes={r['scene'] for r in rows}
assert scenes=={r['scene'] for r in read('data/profile_sources.csv')}
expected=dict(sh4=13,error_only=21,no_error=37,pool=38,on=45,off=45,on_mean=46,both=61,both_means=63)
ref={(r['scene'],r['fold']):r for r in read('results/folds.csv') if r['method']=='sh4'}
assert len(rows)==len(scenes)*4*len(expected)
summary=[]
for m,n in expected.items():
    rs=[r for r in rows if r['method']==m]
    assert {(r['scene'],int(r['fold'])) for r in rs}=={(s,i) for s in scenes for i in range(4)}
    for r in rs:
        b=ref[r['scene'],r['fold']]
        assert r['calibration']==b['calibration'] and r['cameras']==b['test_views'] and int(r['maps'])==n
        assert -1<=float(r['pearson'])<=1 and min(float(r[k]) for k in ('fit_s','predict_s'))>0
    values=[mean(float(r[k]) for r in rs) for k in ['ause','pearson','ause_all_pixels','fit_s','predict_s']]
    if m=='sh4':base=values[0]
    summary.append([m,str(n),str(len(scenes))]+[f'{v:.6f}' for v in values]+[f'{100*(1-values[0]/base):.2f}'])
target='results/profile_summary.csv'
if '--rebuild' in sys.argv:
    with (root/target).open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('method maps scenes ause pearson ause_all_pixels fit_s predict_s reduction_pct'.split())
        writer.writerows(summary)
assert [list(r.values()) for r in read(target)]==summary
subprocess.run([sys.executable,root/'benchmark/check_run.py',root/'data/counter_avs'],check=True)
print('Verified',len(rows),'fold records from',len(scenes),'scenes')
