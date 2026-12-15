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
if pub['scene']=='room':
    arms['on_mean_max']=context+A+ma+['ablation_cov_max']
assert [len(x) for x in arms.values()]==[13,45,46,63,45,46,61,38,47][:len(arms)]
result=dict(scene=pub['scene'],split=man,features=arms,sklearn=sklearn.__version__,folds={})
arms=dict(list(arms.items())[:4])
result["features"]=arms
for panel in (list(arms),):
    for fold in range(4):
        for name in panel:
            started=time.monotonic()
            beat(f'FIT {fold} {name}')
            cols=arms[name]
            y,x,_=ref.load_feature_maps([files[fold]],cols,'rgb')
            if not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('fit inputs')
            fit=ref.train_regressor(y,x,'hgbr')
            rows={}
            record=dict(calibration=views[fold],samples=len(y),fit_seconds=time.monotonic()-started,
                        params=fit.get_params(),rows=rows)
            del x,y
            for i,f in enumerate(files):
                if i==fold: continue
                beat(f'SCORE {fold} {name} {i}')
                y,x,_=ref.load_feature_maps([f],cols,'rgb')
                if not np.isfinite(x).all(): raise ValueError('score inputs')
                pred=fit.predict(x)
                del x
                r=score(y,pred)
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
result['means']={name:sum(v[name]['mean_ause'] for v in result['folds'].values())/4 for name in arms}
atomic_json(Path('paired_results.json'),result)

