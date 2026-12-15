"""Audit compact jobs. Dataset means appear only for a complete roster."""
import argparse,csv,json,math,sys
from pathlib import Path
from statistics import mean

ROSTER={
    'mip':'bicycle bonsai counter flowers garden kitchen room stump treehill'.split(),
    'llff':'fern flower fortress horns leaves orchids room trex'.split(),
    'lf':'africa basket statue torch'.split(),
}
ARMS=('sh4','pool_only','error_only')
def require(test,why):
    if not test:raise ValueError(why)

def audit(a,dataset,scene,target):
    require(a['scene']==scene and a['target']==target,'identity')
    require(bool(a['inputs'])==(dataset!='mip'),'checkpoint family')
    v=a['split']['held_out']
    train=a['split']['train']
    require(len(set(v+train))==len(v)+len(train) and len(v)>=2,'camera overlap')
    if dataset=='lf':require(len(v)==4,'LF roster')
    else:require(sorted(v+train)[::8]==v,'every eighth split')
    f=a['features']
    base=f['sh4']
    require(len(set(base))==len(base)==13 and set(f)==set(ARMS),'baseline')
    require(f['pool_only']==base+['ablation_pool_8'],'pool columns')
    require(f['error_only']==base+[f'ablation_slot8_{i}' for i in range(1,9)],'slot columns')
    require(set(a['labels'])==set(v),'labels')
    folds=a['folds']
    require(set(folds)==set(map(str,range(min(4,len(v))))),'fold roster')
    stats={m:[] for m in ARMS}
    for i,models in folds.items():
        cal=v[int(i)]
        for m in ARMS:
            r=models[m]
            require(r['params']==models['sh4']['params'],'regressor mismatch')
            require(r['calibration']==cal and r['samples']==a['labels'][cal]['valid'],'calibration')
            require(set(r['rows'])==set(v)-{cal},'scored camera set')
            for c,t in r['rows'].items():
                require(t['label_sha256']==a['labels'][c]['label'] and t['pixels']==a['labels'][c]['valid'],'target mismatch')
                require(-1<=t['pearson']<=1 and math.isfinite(t['ause']) and t['predict_s']>0,'metric')
            stats[m].append([mean(t[k] for t in r['rows'].values()) for k in ('ause','pearson','ause_common_mask','predict_s')]+[r['fit_only_s']])
    out={m:list(map(mean,zip(*stats[m]))) for m in ARMS}
    for m in ARMS:require(abs(out[m][0]-a['means'][m])<1e-8,'mean mismatch')
    return out

def report(root):
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['dataset','scene','target','maps','ause','pearson','ause_all_valid','prediction_s','fit_s','ause_gain_vs_13','ause_gain_vs_14'])
    for family,scenes in ROSTER.items():
        for target in (['rgb','depth'] if family=='lf' else ['rgb']):
            results={}
            for s in scenes:
                file=root/family/s/('paired_results.json' if family=='mip' else target+'.json')
                if not file.exists():
                    print('Missing',file,file=sys.stderr)
                    continue
                a=json.loads(file.read_text())
                if target=='depth':
                    rgb=json.loads(file.with_name('rgb.json').read_text())
                    require(rgb['split']==a['split'] and rgb['inputs']==a['inputs'],'RGB/depth mismatch')
                results[s]=audit(a,family,s,target)
            if len(results)==len(scenes):
                results['mean']={m:list(map(mean,zip(*(r[m] for r in results.values())))) for m in ARMS}
            for s,r in results.items():
                for m,n in zip(ARMS,[13,14,21]):
                    w.writerow([family,s,target,n,*r[m],r['sh4'][0]-r[m][0],r['pool_only'][0]-r[m][0]])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    report(p.parse_args().root)
