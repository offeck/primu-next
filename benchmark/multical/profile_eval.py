import sys,json,time,os,hashlib,resource
from pathlib import Path
import numpy as np
import torch,sklearn
import PRIMU_regressor as ref
from primu_paired_eval import BASE,beat,score
from assets import atomic_json
p=Path(sys.argv[1])/'PRIMU/feature_maps_kappa8.00_sh4'
man=json.loads((p/'split_manifest.json').read_text())
views=man['held_out']
pub=json.loads(Path('publisher_manifest.json').read_text())
assert views==pub['held_out'] and sorted(man['train'])==pub['train']
files=[p/'test'/f'{i:05d}_kappa8.00_SH4.npz' for i in range(len(views))]
def group(*keys):
    return [f'ablation_{key}_{i}' for key in keys for i in range(1,9)]
context=BASE+group('valid','angle')
A=group('visibility','slot8')
T=group('visibility_noalpha','slot8_noalpha')
ma=['ablation_cov_mean']
mt=['ablation_cov_mean_noalpha']
from itertools import combinations
from statistics import mean
arms={'sh4':BASE,'pool':context+group('visibility')+['ablation_pool_8'],
      'on':context+A,'both_means':context+A+T+ma+mt}
assert [len(x) for x in arms.values()]==[13,38,45,63]
target=sys.argv[2]
assert target in ('rgb','depth') and len(set(views))==len(views)==4
assert not set(views).intersection(man['train'])
result=dict(target=target,inputs=json.loads(Path('inputs.json').read_text()),scene=pub['scene'],
            split=man,features=arms,sklearn=sklearn.__version__,folds={},means={},labels={})
def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()

def load(i,cols):
    y,x,_=ref.load_feature_maps([files[i]],cols,target)
    assert np.isfinite(x).all()
    if target=='depth':
        with np.load(files[i]) as z:
            gt=z['gt_depth'].reshape(-1)
        valid=np.isfinite(gt)&(gt>0)
    else:
        valid=np.ones(len(y),dtype=bool)
    assert valid.shape==y.shape and valid.sum()>100 and np.isfinite(y[valid]).all()
    meta=dict(total=len(y),valid=int(valid.sum()),mask_sha256=digest(valid),label_sha256=digest(y[valid]))
    assert result['labels'].setdefault(views[i],meta)==meta
    return y[valid],x[valid]

for k in (1,2,3):
    folds=result['folds'][str(k)]={}
    for ids in combinations(range(4),k):
        test=[i for i in range(4) if i not in ids]
        key='+'.join(map(str,ids))
        fold=folds[key]=dict(train=[views[i] for i in ids],test=[views[i] for i in test],models={})
        for name,cols in arms.items():
            beat(f'{target} {key} {name} fit')
            parts=[load(i,cols) for i in ids]
            y,x=[np.concatenate(a,axis=0) for a in zip(*parts)]
            del parts
            start=time.perf_counter()
            model=ref.train_regressor(y,x,'hgbr')
            record=fold['models'][name]=dict(fit_s=time.perf_counter()-start,samples=len(y),
                     params=model.get_params(),rows={})
            del x,y
            for i in test:
                beat(f'{target} {key} {name} score {i}')
                y,x=load(i,cols)
                start=time.perf_counter()
                pred=model.predict(x)
                elapsed=time.perf_counter()-start
                del x
                r=score(y,pred)
                r['retained']=int(np.count_nonzero((y!=0)&(pred!=0)))
                assert r['retained']>100 and r['pearson'] is not None
                r['ause']=float(ref.ause_torch(torch.from_numpy(y),torch.from_numpy(pred))[0])
                assert np.isfinite(r['ause'])
                r.update(predict_s=elapsed,prediction_sha256=digest(pred),label_sha256=digest(y))
                r['mean_abs_error']=r.pop('mean_rgb_abs_error')
                record['rows'][views[i]]=r
            del model
        atomic_json(Path('rolling_results.json'),result)
    summary=result['means'][str(k)]={}
    for name in arms:
        by_view={v:[f['models'][name]['rows'][v] for f in folds.values() if v in f['test']] for v in views}
        assert all(len(rows)==(1 if k==3 else 3) for rows in by_view.values())
        summary[name]={metric:mean(mean(row[metric] for row in rows) for rows in by_view.values())
                       for metric in ('ause','pearson','ause_common_mask')}
    print(target,k,summary,flush=True)
atomic_json(Path(target+'.json'),result)
