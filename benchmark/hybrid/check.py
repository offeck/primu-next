"""Recompute every hybrid selection from its two stored score vectors."""
import json,sys,math,subprocess
from pathlib import Path
from ranking import combine
d=Path(sys.argv[1])
subprocess.run([sys.executable,Path(__file__).resolve().parents[1]/'check_run.py',d],check=True)
first=None
for mode in ('primu','slots','hybrid'):
    a=json.loads((d/(mode+'.json')).read_text())
    assert a['policy']==mode and len(a['records'])==16
    assert all(math.isfinite(a['metrics'][k]) for k in ('psnr','ssim','lpips'))
    initial=a['records'][0]
    state=(initial['before'],initial['ids'])
    if first is None:first=state
    assert first==state
    selected,candidates=map(list,state)
    assert len(set(selected))==4 and not set(selected)&set(candidates)
    for n,r in enumerate(a['records'],4):
        assert r['step']==100*sum(range(4,n+1))
        assert selected==r['before'] and candidates==r['ids']==sorted(set(candidates))
        raw=r['components']
        if mode=='hybrid':
            scores,winner=combine(candidates,raw['primu'],raw['slots'])
        else:
            scores=raw[mode]
            assert len(scores)==len(candidates) and all(map(math.isfinite,scores))
            winner=candidates[scores.index(min(scores))]
        assert r['coverage']==scores and winner==r['winner']
        candidates.remove(winner)
        selected.append(winner)
    print(mode,selected,a['metrics'])
