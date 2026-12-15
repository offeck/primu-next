import sys,os,shutil,json
from pathlib import Path
import assets
scene=sys.argv[1]
extra=json.loads(Path(__file__).with_name('extra.json').read_text())
if scene in extra:
    assets.PINS[scene]=extra[scene]
    assets.photos.URL='https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip'
    assets.photos.LENGTH=4488140217
    assets.photos.ETAG='"44f434fc32391c2d0be9bcd15f22bd6a"'
work=Path(os.environ['WORK'])
model=work/'model'
dest=model/'point_cloud/iteration_30000/point_cloud.ply'
dest.parent.mkdir(parents=True,exist_ok=False)
with assets.scene_inputs(scene,work/'data') as (stream,info):
    with dest.open('xb') as out:
        shutil.copyfileobj(stream,out,2**20)
pin=assets.PINS[scene]
digest=assets.digest(dest)
if dest.stat().st_size!=pin['ply'] or digest!=pin.get('known_ply_sha256',digest):
    raise ValueError('native checkpoint mismatch')
(model/'cfg_args').write_text('Namespace()\n')
meta=dict(scene=scene,training_config=pin['cfg'],camera_names=info['held_out']+info['train'],ply_sha256=digest)
assets.atomic_json(model/'public_checkpoint.json',meta)
assets.atomic_json(Path('public_checkpoint.json'),meta)
assets.atomic_json(Path('publisher_manifest.json'),info)

