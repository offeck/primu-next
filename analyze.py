"""Reproduce the scene-paired analysis and retrospective timings with Python 3."""
import csv, itertools, statistics as stats
from pathlib import Path
root=Path(__file__).resolve().parent

def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

scores={(r['scene'],r['method']):r for r in read('results/scenes.csv')}
times={(r['scene'],r['fold'],r['method']):r for r in read('data/timing.csv')}
scenes=sorted({s for s,m in scores})
assert len(scenes)==9 and len(times)==164
for r in read('results/folds.csv'):
    t=times[r['scene'],r['fold'],r['method']]
    assert 0<float(t['load_fit_s'])<float(t['total_s'])

def measure(s,m,field):
    rows=[times[s,str(f),m] for f in range(4)]
    if field=='fit':
        return stats.mean(float(t['load_fit_s']) for t in rows)
    return stats.mean((float(t['total_s'])-float(t['load_fit_s']))/int(t['scored_views']) for t in rows)

for m in ('sh4','on','on_mean','both_means'):
    print(m)
    for field in ('fit','score'):
        vals=[measure(s,m,field) for s in scenes]
        refs=[measure(s,'sh4',field) for s in scenes]
        print(field,round(stats.mean(vals),4),'s, ratio of means',round(stats.mean(vals)/stats.mean(refs),3),
              'median paired ratio',round(stats.median(v/r for v,r in zip(vals,refs)),3))

for a,b in [('sh4','on'),('sh4','both_means'),('on','both_means'),('on','on_mean')]:
    delta=[float(scores[s,a]['ause'])-float(scores[s,b]['ause']) for s in scenes]
    obs=abs(sum(delta))
    p=stats.mean(abs(sum(x*y for x,y in zip(delta,signs)))>=obs-1e-12
                 for signs in itertools.product((-1,1),repeat=len(delta)))
    loo=[(sum(delta)-x)/(len(delta)-1) for x in delta]
    print(a,b,'wins',sum(x>0 for x in delta),'mean gain',round(stats.mean(delta),5),
          'leave-one-scene-out range',round(min(loo),5),round(max(loo),5),'two-sided sign-flip p',p)
