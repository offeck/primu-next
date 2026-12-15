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
arms={'sh4':BASE,'on':context+A,'on_mean':context+A+ma,'both_means':context+A+T+ma+mt,
      'off':context+T,'off_mean':context+T+mt,'both':context+A+T,
      'pool':context+group('visibility')+['ablation_pool_8']}
arms.pop('off_mean')
arms['no_error']=context+group('visibility')
arms['error_only']=BASE+group('slot8')
assert [len(x) for x in arms.values()]==[13,45,46,63,45,61,38,37,21]
target=sys.argv[2] if len(sys.argv)>2 else 'rgb'
external=Path('inputs.json').exists()
if external:
    arms={k:arms[k] for k in ('sh4','on','both_means','pool')}
result=dict(target=target,inputs=json.loads(Path('inputs.json').read_text()) if external else None,scene=pub['scene'],split=man,features=arms,sklearn=sklearn.__version__,folds={},
            profile=json.loads(Path('profile.json').read_text()))
for panel in (list(arms),):
    for fold in range(min(len(views),4)):
        for name in panel[2*fold:]+panel[:2*fold]:
            started=time.monotonic()
            beat(f'FIT {fold} {name}')
            cols=arms[name]
            y,x,_=ref.load_feature_maps([files[fold]],cols,target)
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
                y,x,_=ref.load_feature_maps([f],cols,target)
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
                rows[views[i]]=r
            assert len(rows)==len(views)-1
            record.update(seconds=time.monotonic()-started,mean_ause=float(np.mean([r['ause'] for r in rows.values()])),
                          maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            result['folds'].setdefault(str(fold),{})[name]=record
            atomic_json(Path('rolling_results.json'),result)
            print('DONE',fold,name,record['mean_ause'],record['seconds'],flush=True)
result['means']={name:sum(v[name]['mean_ause'] for v in result['folds'].values())/len(result["folds"]) for name in arms}
atomic_json(Path(target+'.json' if external else 'paired_results.json'),result)

