"""Cross-dataset pilots with the pinned upstream code and fresh scratch."""
import hashlib,json,os,re,runpy,shutil,subprocess,sys,time,urllib.request,zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
scene=sys.argv[1]
checkout=Path(sys.argv[2]).resolve()
work=Path(os.environ['WORK']).resolve()
data=work/scene
model=work/'reconstruction'
lf=scene in ('basket','statue','africa','torch')
counts=dict(basket=170,statue=152,africa=127,torch=121,horns=62,trex=55,fortress=42,
            room=41,flower=34,leaves=26,orchids=25,fern=20)
assert scene in counts
args=['--source_path',str(data),'--model_path',str(model),'--images','images','-r','2' if lf else '-1','--eval','--data_device','cuda']
if lf:
    args.append('--useLF360')
def beat(msg):
    if os.getenv('PRIMU_HEARTBEAT'):
        h=Path(os.environ['PRIMU_HEARTBEAT'])
        t=h.with_suffix('.next')
        t.write_text(msg)
        t.replace(h)
if sys.argv[3:]==['train']:
    sys.path.insert(0,str(checkout))
    import gaussian_renderer
    original=gaussian_renderer.gsplat_render
    calls=0
    def progress(*a,**kw):
        global calls
        value=original(*a,**kw)
        calls+=1
        if calls%250==0: beat(f'{scene} training render {calls}')
        return value
    gaussian_renderer.gsplat_render=progress
    sys.argv=[str(checkout/'train.py'),*args,'--iterations','30000','--seed','42','--save_iterations','30000','--checkpoint_iterations','30000']
    runpy.run_path(sys.argv[0],run_name='__main__')
    sys.exit(0)
if lf:
    key,size,root,pin=('1U-Hly00DmqtAIGaPkF-Eu_B_q0Frsbh1',735260596,'LF',
         '6a6585959a7118d117fa23ee232dc681aebb97b19f3427cd0f89f27a4b7f47e4')
else:
    key,size,root,pin=('11PhkBXZZNYTD2emdG1awALlhCnkq7aN-',1793735430,'nerf_llff_data',
         '3a051e09bafb6e44172e28de5d893f1065624b2c815057a632c55e0a99de4609')
url='https://drive.usercontent.google.com/download?id='+key+'&export=download&confirm=t'
archive=work/'input.zip'
with archive.open('xb') as f:
    for start in range(0,size,32*1024**2):
        end=min(start+32*1024**2,size)-1
        for attempt in range(3):
            try:
                req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                with urllib.request.urlopen(req,timeout=80) as r:
                    assert r.headers['Content-Range']==f'bytes {start}-{end}/{size}'
                    block=r.read(end-start+2)
                    assert len(block)==end-start+1
                break
            except Exception:
                if attempt==2: raise
                time.sleep(3)
        f.write(block)
        beat(f'{scene} downloaded {end+1}/{size}')
data.mkdir()
files={}
with zipfile.ZipFile(archive) as z:
    assert hashlib.sha256(repr(sorted((i.filename,i.CRC,i.file_size) for i in z.infolist())).encode()).hexdigest()==pin
    if lf:
        meta=z.read(f'LF/{scene}/transforms.json')
        frames=json.loads(meta)['frames']
    for i in z.infolist():
        prefix=f'{root}/{scene}/'
        if not i.filename.startswith(prefix): continue
        rel=i.filename[len(prefix):].removeprefix('colmap/')
        if not re.fullmatch(r'images/[\w.-]+\.(?:png|jpe?g)|sparse/0/(?:cameras|images|points3D)\.bin|depth_gt_0[0-3]\.npy',rel,re.I): continue
        out=data/rel
        out.parent.mkdir(exist_ok=True,parents=True)
        with z.open(i) as src,out.open('xb') as dst: shutil.copyfileobj(src,dst)
        files[rel]=hashlib.sha256(out.read_bytes()).hexdigest()
assert len(files)==counts[scene]+3+4*lf
if lf:
    import pycolmap
    assert pycolmap.__version__=='3.12.6'
    files['transforms.json']=hashlib.sha256(meta).hexdigest()
    model_in=pycolmap.Reconstruction(str(data/'sparse/0'))
    by_id={int(f['colmap_im_id']):f['file_path'] for f in frames}
    assert len(frames)==len(by_id)==counts[scene] and set(by_id)==set(model_in.images.keys())
    assert set(by_id.values())=={k for k in files if k.startswith('images/')}
    assert sorted(by_id,key=lambda i:model_in.images[i].name)==sorted(by_id,key=by_id.get)
    for i,path in by_id.items():
        model_in.images[i].name=Path(path).name
    mapped=work/'mapped'
    mapped.mkdir()
    model_in.write_binary(str(mapped))
    dense=work/'dense'
    beat('Recreating LF undistorted inputs with COLMAP')
    dense.mkdir()
    pycolmap.undistort_images(str(dense),str(mapped),str(data/'images'))
    registered=pycolmap.Reconstruction(str(dense/'sparse'))
    assert registered.num_reg_images()==counts[scene]
    assert all(c.model.name in ('SIMPLE_PINHOLE','PINHOLE') for c in registered.cameras.values())
    (data/'images').rename(work/'original_images')
    (data/'sparse').rename(work/'original_sparse')
    (dense/'images').rename(data/'images')
    (data/'sparse').mkdir()
    (dense/'sparse').rename(data/'sparse/0')
    for item in sorted(data.rglob('*')):
        if item.is_file():
            files['derived/'+str(item.relative_to(data))]=hashlib.sha256(item.read_bytes()).hexdigest()
def run(*cmd):
    subprocess.run([sys.executable,*cmd],check=True)
start=time.monotonic()
run(__file__,scene,checkout,'train')
checkpoint=model/'point_cloud/iteration_30000/point_cloud.ply'
with checkpoint.open('rb') as f:
    digest=hashlib.file_digest(f,'sha256').hexdigest()
Path('inputs.json').write_text(json.dumps(dict(scene=scene,source=files,ply=digest,training_s=time.monotonic()-start)))
run(here/'profile_features.py',*args)
for target in (['rgb','depth'] if lf else ['rgb']):
    run(here/'profile_eval.py',model,target)
