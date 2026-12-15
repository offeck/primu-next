"""Audit a new output directory. Deliberately rejects partial runs."""
import json,sys,math
from pathlib import Path
from statistics import mean
folder=Path(sys.argv[1])
def read(name):return json.loads((folder/name).read_text())
if (folder/'primu.json').exists():
    pair=[read(k+'.json') for k in ('primu','slots')]
    assert pair[0]['records'][0]['before']==pair[1]['records'][0]['before']
    for name,p in zip(('primu','slots'),pair):
        assert len(p['records'])==16 and p['policy']==name
        for n,r in enumerate(p['records'],4):
            assert len(set(r['before']))==len(r['before'])==n
            assert r['step']==100*sum(range(4,n+1))
            ids=r['ids']
            assert len(set(ids))==len(ids)==len(r['coverage']) and not set(ids)&set(r['before'])
            assert all(map(math.isfinite,r['coverage']))
            assert r['winner']==ids[r['coverage'].index(min(r['coverage']))]
            if n>4:
                assert r['before']==previous['before']+[previous['winner']]
                assert set(ids)==set(previous['ids'])-{previous['winner']}
            previous=r
        assert all(math.isfinite(p['metrics'][k]) for k in ('psnr','ssim','lpips'))
        print(name,p['metrics'],'selection seconds',sum(r['seconds'] for r in p['records']))
    assert pair[0]['records'][0]['ids']==pair[1]['records'][0]['ids']
    sys.exit(0)

def audit(a):
    s=a['split']
    views=s['held_out']
    assert len(set(views+s['train']))==len(views)+len(s['train'])
    assert len(a['folds'])==min(4,len(views))
    methods={'sh4':13,'on':45,'both_means':63,'pool':38}
    if not a.get('inputs'):
        methods.update(on_mean=46,off=45,both=61,no_error=37,error_only=21)
    assert {m:len(cols) for m,cols in a['features'].items()}==methods
    assert [r['camera'] for r in a['profile']['views']]==views
    for i in range(len(a['folds'])):
        arms=a['folds'][str(i)]
        assert set(arms)==set(methods)
        for m,r in arms.items():
            assert r['calibration']==views[i] and set(r['rows'])==set(views)-{views[i]}
            assert r['fit_only_s']>0 and r['fit_cpu_s']>0
            for c,t in r['rows'].items():
                assert t['label_sha256']==arms['sh4']['rows'][c]['label_sha256']
                assert t['predict_s']>0 and t['retained']>=100
                assert math.isfinite(t['ause']) and -1<=t['pearson']<=1
            assert abs(mean(t['ause'] for t in r['rows'].values())-r['mean_ause'])<1e-8
    for m in methods:
        rows=[f[m] for f in a['folds'].values()]
        assert abs(mean(r['mean_ause'] for r in rows)-a['means'][m])<1e-8
        print(a['scene'],a.get('target','rgb'),m,'AUSE',a['means'][m],
              'fit seconds',mean(r['fit_only_s'] for r in rows),
              'prediction seconds',mean(t['predict_s'] for r in rows for t in r['rows'].values()))
if (folder/'rgb.json').exists():
    rgb=read('rgb.json')
    audit(rgb)
    if rgb['scene'] in ('africa','statue','basket','torch'):
        depth=read('depth.json')
        assert depth['target']=='depth' and depth['split']==rgb['split'] and depth['inputs']==rgb['inputs']
        audit(depth)
else:
    audit(read('paired_results.json'))
