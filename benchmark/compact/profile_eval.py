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
arms={'sh4':BASE,'pool_only':BASE+['ablation_pool_8'],
      'error_only':BASE+[f'ablation_slot8_{i}' for i in range(1,9)]}
assert [len(set(v)) for v in arms.values()]==[13,14,21]
assert len(views)>=2 and len(set(views))==len(views) and not set(views)&set(man['train'])
target=sys.argv[2] if len(sys.argv)>2 else 'rgb'
external=Path('inputs.json').exists()
assert target in ('rgb','depth')
labels={}
def load(i,cols):
    y,x,_=ref.load_feature_maps([files[i]],cols,target)
    if target=='depth':
        with np.load(files[i]) as z:
            gt=z['gt_depth'].reshape(-1)
        valid=np.isfinite(gt)&(gt>0)
        x,y=x[valid],y[valid]
    else:
        valid=np.ones(len(y),dtype=bool)
    assert len(y)>100 and x.shape==(len(y),len(cols)) and np.isfinite(y).all()
    meta=dict(valid=len(y),total=len(valid),mask=hashlib.sha256(valid.tobytes()).hexdigest(),
              label=hashlib.sha256(y.tobytes()).hexdigest())
    assert labels.setdefault(views[i],meta)==meta
    return y,x,None
result=dict(labels=labels,target=target,inputs=json.loads(Path('inputs.json').read_text()) if external else None,scene=pub['scene'],split=man,features=arms,sklearn=sklearn.__version__,folds={},
            profile=json.loads(Path('profile.json').read_text()))
for panel in (list(arms),):
    for fold in range(min(len(views),4)):
        for name in panel[fold%3:]+panel[:fold%3]:
            started=time.monotonic()
            beat(f'FIT {fold} {name}')
            cols=arms[name]
            y,x,_=load(fold,cols)
            if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('fit inputs')
            t=time.perf_counter()
            cpu=time.process_time()
            fit=ref.train_regressor(y,x,'hgbr')
            fit_s=time.perf_counter()-t
            fit_cpu_s=time.process_time()-cpu
            rows={}
            record=dict(calibration=views[fold],samples=len(y),fit_seconds=time.monotonic()-started,
                        fit_only_s=fit_s,fit_cpu_s=fit_cpu_s,trees=int(fit.n_iter_),params=fit.get_params(),rows=rows)
            del x,y
            for i,f in enumerate(files):
                if i==fold: continue
                beat(f'SCORE {fold} {name} {i}')
                y,x,_=load(i,cols)
                if not np.isfinite(x).all(): raise ValueError('score inputs')
                t=time.perf_counter()
                cpu=time.process_time()
                pred=fit.predict(x)
                predict_s=time.perf_counter()-t
                predict_cpu_s=time.process_time()-cpu
                if not np.isfinite(pred).all(): raise ValueError('invalid prediction')
                del x
                r=score(y,pred)
                r.update(predict_s=predict_s,predict_cpu_s=predict_cpu_s)
                r['retained']=int(np.count_nonzero((y!=0)&(pred!=0)))
                if r['retained']<100: raise ValueError('too few pixels')
                r['ause']=float(ref.ause_torch(torch.from_numpy(y),torch.from_numpy(pred))[0])
                r['prediction_sha256']=hashlib.sha256(pred.tobytes()).hexdigest()
                r['label_sha256']=hashlib.sha256(y.tobytes()).hexdigest()
                assert np.isfinite(r['ause']) and r['pearson'] is not None
                r['mean_abs_error']=r.pop('mean_rgb_abs_error')
                rows[views[i]]=r
            assert len(rows)==len(views)-1
            record.update(seconds=time.monotonic()-started,mean_ause=float(np.mean([r['ause'] for r in rows.values()])),
                          maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            result['folds'].setdefault(str(fold),{})[name]=record
            atomic_json(Path('rolling_results.json'),result)
            print('DONE',fold,name,record['mean_ause'],record['seconds'],flush=True)
result['means']={name:sum(v[name]['mean_ause'] for v in result['folds'].values())/len(result["folds"]) for name in arms}
atomic_json(Path(target+'.json' if external else 'paired_results.json'),result)
