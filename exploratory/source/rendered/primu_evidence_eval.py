"""Room evidence study: equal fit dataset for feature-only HGB contrasts."""
import json,os,sys,math
from pathlib import Path
import numpy as np

def main(model):
    import PRIMU_regressor as ref
    from primu_paired_eval import BASE,CAL,beat,score
    from primu_evidence_stats import names
    p=Path(model)
    folder=p/'PRIMU/feature_maps_kappa8.00_sh4'
    man=json.loads((folder/'split_manifest.json').read_text())
    pub=json.loads((p/'public_checkpoint.json').read_text())
    views=man['held_out']; train=man['train']
    files=sorted((folder/'test').glob('*_kappa8.00_SH4.npz'))
    if len(views)!=39 or len(train)!=272 or len(set(views)|set(train))!=311 or len(files)!=39 or [int(p.name[:5]) for p in files]!=list(range(39)):
        raise ValueError('Room camera roster differs')
    if pub['ply_sha256']!='7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201':
        raise ValueError('Room checkpoint identity differs')
    context=[f'ablation_{f}_{i}' for f in ('valid','angle','visibility') for i in range(1,9)]
    pool=BASE+context+['ablation_pool_8']
    allsrc=BASE+context+['ablation_all_pool']
    slot=BASE+context+[f'ablation_slot8_{i}' for i in range(1,9)]
    a=lambda ns:['ablation_'+n for n in ns]
    arms={
      'sh4':BASE,'pool8':pool,'slots8':slot,
      'all_source_pool':allsrc,
      'all_source_pool_plus_support':allsrc+a(['all_support']),
      'pool8_max_coverage_control':pool+a(['cov_max']),
      'pool8_mean_coverage':pool+a(['cov_mean']),
      'pool8_harmonic_coverage':pool+a(['cov_hmean']),
      'pool8_logmeanexp_coverage':pool+a(['cov_lme']),
      'pool8_quantiles_dispersion':pool+a(['cov_median','cov_q10','cov_q90','cov_std']),
      'pool8_direction_support':pool+a(['cov_weighted','cov_support','cov_good_count','cov_direction_div']),
      'pool8_all_summaries':pool+a(names[:-2]),
      'pool8_alpha_depth_control':pool+['ray_alpha','ray_depth_mean'],
      'pool8_ray_depth_disagreement':pool+['ray_alpha','ray_depth_mean','ray_depth_sd'],
      'pool8_all_summaries_and_ray':pool+a(names[:-2])+['ray_alpha','ray_depth_mean','ray_depth_sd'],
    }
    out={}
    for arm, features in arms.items():
        beat('FIT '+arm)
        x=[];y=[]
        for j,i in enumerate(CAL):
            yy,xx,_=ref.load_feature_maps([files[i]],features,'rgb')
            idx=np.random.default_rng(20261214+j).choice(len(yy),size=40000,replace=False)
            x.append(xx[idx]);y.append(yy[idx])
        model=ref.train_regressor(np.concatenate(y),np.concatenate(x),'hgbr')
        rows={}
        for i,path in enumerate(files):
            if i in CAL:continue
            beat(f'SCORE {arm} {i}')
            yy,xx,_=ref.load_feature_maps([path],features,'rgb')
            rows[views[i]]=score(yy,model.predict(xx))
        out[arm]=rows
        dest=Path(os.environ['PRIMU_ROLLING_OUTPUT'])
        tmp=dest.with_name(dest.name+'.tmp')
        tmp.write_text(json.dumps({'completed_arms':list(out),'per_camera':out},allow_nan=False))
        tmp.replace(dest)
    means={k:sum(r['ause_common_mask'] for r in v.values())/len(v) for k,v in out.items()}
    dst=p/'paired_results.json'
    with dst.open('x') as x:
        json.dump({'manifest':man,'calibration':[views[i] for i in CAL],'per_camera':out,'means':means},x,indent=2,allow_nan=False)
    print(means,flush=True)
if __name__=='__main__': main(sys.argv[1])
