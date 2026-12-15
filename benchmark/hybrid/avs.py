"""Paired AVS pilot for the pinned PRIMU source. Run once per policy in a fresh process."""
import csv, json, math, os, runpy, sys, time
from pathlib import Path
import torch

policy, checkout, data, output = sys.argv[1:5]
from ranking import combine
assert policy in ('primu','slots','hybrid') and not Path(output).exists()
sys.path.insert(0, checkout)
import active
import PRIMU_create_feature_maps as base

records = []
def beat(msg):
    if os.getenv('PRIMU_HEARTBEAT'):
        p=Path(os.environ['PRIMU_HEARTBEAT'])
        tmp=p.with_suffix('.next')
        tmp.write_text(msg)
        tmp.replace(p)

def unit(x):
    return torch.nn.functional.normalize(x,dim=-1)

def slot_bank(g, cams, pipe, bg):
    m=base.VisMapMode
    values=[]
    for cam in cams:
        v=base.backproject(cam,g,pipe,bg)['bp_scalars']
        count=v[:,m.PixCount]
        good=(count>0)&(v[:,m.SUM]>1e-8)
        q=torch.where(good,v[:,m.SUMnoAlpha]/count.clamp_min(1),0)
        if not torch.isfinite(q).all() or (q<0).any():
            raise ValueError('bad coverage')
        values.append(q)
    return torch.stack(values,1),torch.stack([c.camera_center for c in cams])

def slot_field(xyz, center, bank):
    q,centers=bank
    out=[]
    for x,v in zip(xyz.split(65536),q.split(65536)):
        cosine=(unit(x[:,None]-centers)*unit(x-center)[:,None]).sum(-1).clamp(-1,1)
        idx=torch.argsort(cosine.masked_fill(v<=0,-torch.inf),descending=True,stable=True,dim=1)[:,:8]
        out.append((v.gather(1,idx)*torch.exp(8*(cosine.gather(1,idx)-1))).sum(1,True)/8)
    return torch.cat(out)

class Selector:
    def __init__(self,args):
        self.args=args

    @torch.no_grad()
    def nbvs(self,gaussians,scene,num_views,dataset,pipe,background,iteration,*args,**kwargs):
        g=gaussians
        train=scene.getTrainCameras()
        ids=list(scene.get_candidate_set())
        candidates=scene.getCandidateCameras()
        n=len(train)
        assert n==4+len(records) and num_views==1 and iteration==100*sum(range(4,n+1))
        assert len(ids)==len(candidates)>0 and not set(ids)&set(scene.train_idxs)
        tests={c.image_name for c in scene.getTestCameras()}
        assert not tests.intersection(c.image_name for c in train+candidates)
        if records:
            assert list(scene.train_idxs)==records[-1]['before']+[records[-1]['winner']]
        torch.cuda.synchronize()
        start=time.perf_counter()
        ids=list(map(int,ids))
        assert ids==sorted(set(ids))
        modes=['primu','slots'] if policy=='hybrid' else [policy]
        if 'primu' in modes:
            f=base.compute_gaussian_representations(g,scene,dataset,pipe,sh_deg=4,kappa=8.)
            sh=f['visibility'][...,1].float().reshape(-1,1,25)
        if 'slots' in modes:
            bank=slot_bank(g,train,pipe,background)
        def field(cam,mode):
            if mode=='primu':
                colors=base.eval_sh(4,sh,unit(g.get_xyz-cam.camera_center))
            else:
                colors=slot_field(g.get_xyz,cam.camera_center,bank)
            return base.render(cam,g,pipe,background[:1],override_color=colors.contiguous())['render'].mean(0)
        if 'primu' in modes and not records:
            expected=base.render_feature_maps(dataset,g,pipe,f,train[:1],4)[0]['visibility_map_MAXnoAlpha_sh4']
            torch.testing.assert_close(field(train[0],'primu'),torch.as_tensor(expected,device='cuda'),rtol=2e-4,atol=2e-5)
        raw={m:[] for m in modes}
        for i,cam in enumerate(candidates):
            if i%16==0:
                beat(f'{policy} {iteration} candidate {i}/{len(ids)}')
            for m in modes:
                raw[m].append(field(cam,m).mean())
        raw={m:torch.stack(v).tolist() for m,v in raw.items()}
        assert all(math.isfinite(x) for v in raw.values() for x in v)
        if policy=='hybrid':
            scores,winner=combine(ids,raw['primu'],raw['slots'])
        else:
            scores=raw[policy]
            winner=ids[scores.index(min(scores))]
        records.append(dict(step=iteration,before=list(map(int,scene.train_idxs)),ids=ids,
                            components=raw,coverage=scores,winner=winner,seconds=time.perf_counter()-start))
        return [winner]

# Track completed render calls even during the last 11600 training iterations.
import gaussian_renderer
original_render=gaussian_renderer.gsplat_render
calls=0
def progress(*args,**kwargs):
    global calls
    value=original_render(*args,**kwargs)
    calls+=1
    if calls%250==0:
        beat(f'{policy} train/evaluation render {calls}')
    return value
gaussian_renderer.gsplat_render=progress
active.methods_dict['PRIMU']=Selector
script=str(Path(checkout)/'active_train.py')
sys.argv=[script,'--source_path',data,'--model_path',output,'--schema','v20seq1_inplace',
          '--method','PRIMU','--iterations','30000','--eval','--advanced_report',
          '--sh_up_every','5000','--test_iterations','30000',*sys.argv[5:]]
runpy.run_path(script,run_name='__main__')
assert len(records)==16
with open(Path(output)/'reconstruction_metrics.csv') as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='test' and int(r['iteration'])==30000]
assert len(rows)==1
metrics={k:float(rows[0][k]) for k in ('psnr','ssim','lpips')}
assert all(map(math.isfinite,metrics.values()))
if policy!='primu':
    assert records[0]['before']==json.loads(Path('primu.json').read_text())['records'][0]['before']
Path(policy+'.json').write_text(json.dumps(dict(policy=policy,records=records,metrics=metrics,
    seconds=float((Path(output)/'total_training_time.txt').read_text())),allow_nan=False))
