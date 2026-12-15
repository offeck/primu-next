"""Frozen seven-scene experiment: train first, lock, only then export final scenes.

Large here means 114 source-scene images, not hundreds of scenes. No target
scene calibration and no model selection on the final two scenes.
"""
import argparse, hashlib, json, os, pickle, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import suite_r3 as s

TRAIN = ('garden','bicycle','counter','kitchen')
DEV = ('room',)
FINAL = ('bonsai','stump')
VIEW_COUNTS = {'garden':24,'bicycle':25,'counter':30,'kitchen':35,'room':39,'bonsai':37,'stump':16}

def export_scene(exporter, workspace, name, phase, lock=None, lockhash=None, receipts=None):
    out = workspace/name
    cmd = [sys.executable,'-B',str(exporter),'--scene',name,'--output',str(out),'--phase',phase]
    if lock:
        if not lockhash or s.sha(lock)!=lockhash:raise ValueError('pre-export training lock mismatch')
        cmd += ['--lock',str(lock),'--lock-sha256',lockhash]
    s.beat(f'EXPORT {phase} {name}')
    p = subprocess.run(cmd, check=False)
    if p.returncode:
        raise RuntimeError(f'scene export failed {name}: {p.returncode}')
    s.check_stop()
    m, files = s.manifest(out)
    receipt_path = out/'export_receipt.json'
    receipt = json.loads(receipt_path.read_text())
    expected_base = exporter.parent
    old = exporter.parents[2]/'primu_course_20261213'
    source_paths = [expected_base/n for n in ('assets.py','export.py','PINS.json','PROTOCOL.md')]
    source_paths += [old/n for n in ('public_garden.py','garden_data4.py','patch_sh4.py')]
    expected_files = {p.name:s.sha(p) for p in source_paths}
    pins = json.loads((expected_base/'PINS.json').read_text())
    # The pins file is the scene mapping, as consumed by the reviewed exporter.
    if 'scenes' in pins: pins = pins['scenes']
    expected_lock = lockhash if phase != 'train' else None
    if not (receipt.get('complete') is True and receipt.get('protocol') == 'primu-ms-sh1-v1'
            and receipt.get('scene') == name and receipt.get('phase') == phase
            and receipt.get('lock_sha256') == expected_lock
            and receipt.get('source_sha256') == os.environ.get('BOOKING_SOURCE_SHA256')
            and receipt.get('job_id') == os.environ.get('PBS_JOBID')
            and receipt.get('files') == expected_files and receipt.get('pin') == pins[name]
            and receipt.get('appearance_sh') == 1 and receipt.get('evidence_sh') == 4
            and receipt.get('channels') == s.BASE and receipt.get('transform_parity') is True):
        raise ValueError('export receipt identity mismatch')
    split_path = out/'PRIMU/feature_maps_kappa8.00_sh4/split_manifest.json'
    if (s.sha(split_path) != receipt['split_sha256']
        or s.sha(out/'publisher_manifest.json') != receipt['publisher_manifest_sha256']):
        raise ValueError('export source/split digest mismatch')
    if (len(files) != VIEW_COUNTS[name] or m.get('scene') != name or m.get('phase') != phase
        or m.get('protocol') != 'primu-ms-sh1-v1' or m.get('lock_sha256') != expected_lock
        or m.get('appearance_sh') != 1 or m.get('evidence_sh') != 4 or m.get('channels') != s.BASE):
        raise ValueError('wrong scene/split view protocol')
    rows = receipt['views']
    if len(rows) != len(files) or [r['index'] for r in rows] != list(range(len(files))) or [r['view'] for r in rows] != m['held_out']:
        raise ValueError('export ordered view identities mismatch')
    for path,row in zip(files,rows):
        if path.stat().st_size != row['bytes'] or s.sha(path) != row['sha256']:
            raise ValueError('export map bytes/digest mismatch')
    if receipts is not None:
        import shutil
        dst=receipts/name
        dst.mkdir(parents=True,exist_ok=False)
        for filename,src in [('export_receipt.json',receipt_path),('publisher_manifest.json',out/'publisher_manifest.json'),('split_manifest.json',split_path),('preflight.json',out/'preflight.json')]:
            if not src.is_file():raise ValueError('missing scene receipt '+str(src))
            shutil.copyfile(src,dst/filename)
            if s.sha(src)!=s.sha(dst/filename):raise ValueError('receipt copy mismatch')
    return m, files


def main(exporter, workspace, output):
    s.structural_gpu_checks()
    workspace.mkdir(parents=True,exist_ok=False)
    output.mkdir(parents=True,exist_ok=False)
    models_dir = output/'models'
    models_dir.mkdir()
    scene_manifests = {}
    files_by_scene = {}
    for name in TRAIN:
        scene_manifests[name], files_by_scene[name] = export_scene(exporter,workspace,name,'train',receipts=output/'by_scene')
    results = {'protocol':'primu-ms-sh1-v1','source_scenes':list(TRAIN),'development_scenes':list(DEV),'final_scenes':list(FINAL),
               'reconstruction_revision':'full geometry, SH1 appearance, SH4 evidence',
               'target_adaptation':False,'neural_dtype':'float64','precision_revision':'r3','label_budget_per_fit':160000,'planned_steps':8192,'arms':{},'banks':{},
               'source_manifests':scene_manifests, 'source_views':sum(len(v) for v in files_by_scene.values()),
               'scope':'114 source-scene images; 4 source scenes; small-scene-count transfer experiment'}
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    all_models=[]
    for dose in ('four_each','all_source'):
        selected=[]
        for name in TRAIN:
            ids = (0,2,4,6) if dose=='four_each' else tuple(range(len(files_by_scene[name])))
            selected += [(name,i,files_by_scene[name][i]) for i in ids]
        # Equal samples per view, all arms matched. Scene imbalance is reported.
        bank,y,mu,sd,ym,ys,indices=s.build_bank(selected,160000,s.BASE)
        results['banks'][dose]=indices
        center=((bank[:,:,s.RADIUS,s.RADIUS].float()-mu)/sd).clamp(-12,12)
        x_cpu,y_cpu=center.cpu().numpy(),y.cpu().numpy()
        for label,chosen in [('map3',s.THREE),('map13',list(range(13)))]:
            for kind in ('linear','hgbr'):
                tag=f'{dose}_{label}_{kind}'
                s.beat('FIT '+tag)
                t0=time.monotonic()
                reg=LinearRegression() if kind=='linear' else HistGradientBoostingRegressor(max_iter=150,learning_rate=.3,early_stopping=False,random_state=42,categorical_features=None)
                reg.fit(x_cpu[:,chosen],y_cpu)
                p=models_dir/(tag+'.pkl')
                with p.open('xb') as f:pickle.dump({'model':reg,'mu':mu.cpu().numpy(),'sd':sd.cpu().numpy(),'channels':chosen,'columns':s.BASE},f)
                all_models.append({'tag':tag,'kind':kind,'path':str(p.relative_to(output)),'channels':chosen})
                results['arms'][tag]={'fit_seconds':time.monotonic()-t0,'per_camera':{}}
            for kernel in (1,3,5):
                for seed in s.SEEDS:
                    tag=f'{dose}_{label}_conv{kernel}_seed{seed}'
                    net,info=s.fit_neural(bank,y,mu,sd,ym,ys,chosen,kernel,seed,models_dir,tag,steps=8192)
                    all_models.append({'tag':tag,'kind':'neural','path':str((models_dir/(tag+'.pt')).relative_to(output)),
                                       'channels':chosen,'kernel':kernel})
                    results['arms'][tag]={**info,'per_camera':{}}
                    del net
            s.atomic_json(output/'training_progress.json',results)
        del bank,y,center,x_cpu,y_cpu
        torch.cuda.empty_cache()
    # All model and normalization state is frozen before any final scene is loaded.
    s.atomic_json(output/'model_roster.json',all_models)
    artifacts={str(p.relative_to(output)):s.sha(p) for p in models_dir.iterdir() if p.is_file()}
    artifacts['model_roster.json']=s.sha(output/'model_roster.json')
    lock={'protocol':'primu-ms-sh1-v1','train':list(TRAIN),'dev':list(DEV),'final':list(FINAL),
          'complete':True,'artifacts':artifacts,'hyperparameter_selection':'none; fixed in source before evaluation'}
    s.atomic_json(output/'training_lock.json',lock)
    s.atomic_json(output/'training_results.json',results)
    lockpath=output/'training_lock.json'
    lockhash=s.sha(lockpath)
    # Development is descriptive; no refit/selection follows its evaluation.
    for name in DEV+FINAL:
        m,files=export_scene(exporter,workspace,name,'dev' if name in DEV else 'final',lockpath,lockhash,receipts=output/'by_scene')
        if s.sha(lockpath)!=lockhash:raise ValueError('training lock changed')
        results.setdefault('evaluation_manifests',{})[name]=m
        # Load all small heads once for a scene. Frozen 3DGS exporter has exited.
        loaded=[]
        for item in all_models:
            p=output/item['path']
            if s.sha(p)!=artifacts[item['path']]:raise ValueError('frozen predictor changed')
            if item['kind']=='neural':
                ck=torch.load(p,map_location='cuda',weights_only=False)
                if not ck['complete'] or ck['info'].get('neural_dtype')!='float64' or any(v.dtype!=torch.float64 for v in ck['model'].values()):raise ValueError('incomplete or non-FP64 neural fit')
                inf=ck['info']
                net=s.ConvHead(len(item['channels']),item['kernel']).double().cuda().eval()
                net.load_state_dict(ck['model'])
                loaded.append((item,net,inf['mu'].cuda(),inf['sd'].cuda(),inf['label_mean'].cuda(),inf['label_std'].cuda()))
                del ck
            else:
                with p.open('rb') as f:obj=pickle.load(f)
                loaded.append((item,obj,None,None,None,None))
        for i,path in enumerate(files):
            s.beat(f'SCORE frozen heads {name} {i+1}/{len(files)}')
            xx,yy=s.load_map(path,s.BASE)
            for item,net,mu,sd,ym,ys in loaded:
                if item['kind']=='neural':pred=s.infer_net(net,xx,item['channels'],mu,sd,ym,ys)
                else:
                    mat=xx.permute(1,2,0).reshape(-1,len(s.BASE))
                    mat=((mat-torch.as_tensor(net['mu'],device='cuda'))/torch.as_tensor(net['sd'],device='cuda')).clamp(-12,12)[:,item['channels']]
                    pred=net['model'].predict(mat.cpu().numpy())
                results['arms'][item['tag']]['per_camera'][name+'/'+m['held_out'][i]]=s.metrics(yy,pred)
            s.atomic_json(output/'rolling_results.json',results)
        del loaded
        torch.cuda.empty_cache()
    results['training_lock_sha256']=lockhash
    results['scene_macro_means']={tag:{scene:float(np.mean([r['ause_common_mask'] for k,r in v['per_camera'].items() if k.startswith(scene+'/')])) for scene in DEV+FINAL} for tag,v in results['arms'].items()}
    results['final_scene_equal_weight_mean']={tag:float(np.mean([v[x] for x in FINAL])) for tag,v in results['scene_macro_means'].items()}
    s.check_stop()
    expected_keys = {name+'/'+view for name,man in results['evaluation_manifests'].items() for view in man['held_out']}
    if len(all_models)!=44 or len({x['tag'] for x in all_models})!=44 or len(expected_keys)!=92:
        raise ValueError('incomplete model or scene roster')
    if set(results['arms']) != {x['tag'] for x in all_models}:
        raise ValueError('result arm roster differs')
    for tag,row in results['arms'].items():
        if set(row['per_camera']) != expected_keys:
            raise ValueError('incomplete score coverage '+tag)
    results['summary_means_protocol']='final_scene_equal_weight_mean; development excluded'
    results['means']=results['final_scene_equal_weight_mean']
    results['peak_allocated_gpu_bytes']=torch.cuda.max_memory_allocated()
    results['peak_reserved_gpu_bytes']=torch.cuda.max_memory_reserved()
    s.atomic_json(output/'results.json',results)
    hashes = {str(p.relative_to(output)):s.sha(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name not in ('artifacts.json','COMPLETE')}
    s.atomic_json(output/'artifacts.json',hashes)
    s.check_stop()
    (output/'COMPLETE').write_text('complete\n')
    s.beat('MULTISCENE_SUITE_COMPLETE')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--exporter',type=Path,required=True)
    ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    import signal
    signal.signal(signal.SIGTERM,s.request_stop)
    signal.signal(signal.SIGINT,s.request_stop)
    main(a.exporter,a.workspace,a.output)
