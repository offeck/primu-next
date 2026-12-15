"""Room evidence study: equal fit dataset for feature-only HGB contrasts."""
import json,os,sys,math
from pathlib import Path
import numpy as np

def main(model):
    import PRIMU_regressor as ref
    from primu_paired_eval import BASE,CAL,beat,score
    from primu_cluster_planes import STATS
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
    cols=lambda stem:[f"ablation_{stem}_{j}" for j in range(8)]
    top=cols("top_error")+cols("top_present")
    grouped=cols("group_error")+cols("group_present")
    extra=["ablation_"+n for n in STATS]
    arms={
        "sh4":BASE,
        "sh4_extra":BASE+extra,
        "slots8":BASE+top,
        "slots8_extra":BASE+top+extra,
        "groups8":BASE+grouped,
        "groups8_extra":BASE+grouped+extra,
        "all_pool":BASE+["ablation_all_pool"],
    }
    groups=json.loads((p/"camera_groups.json").read_text())["members"]
    roster=[name for group in groups for name in group]
    if len(groups)!=8 or not all(groups) or len(roster)!=272 or set(roster)!=set(train):
        raise ValueError("camera clustering differs from the frozen source roster")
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
