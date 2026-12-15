"""Synthetic split, feature and mask checks without a GPU or a dataset."""
import os,sys,json,runpy,tempfile,types
from pathlib import Path
import numpy as np
from report import audit
from unittest.mock import patch
src=Path(__file__).with_name('profile_eval.py').resolve()

def test(target,n,external):
    views=list("ABCDE")[:n]
    split=dict(train=[c+str(i) for c in views for i in range(7)],held_out=views,scene='test')
    p=Path('PRIMU/feature_maps_kappa8.00_sh4')
    (p/'test').mkdir(parents=True)
    for f in (p/'split_manifest.json',Path('profile.json'),Path('publisher_manifest.json')):
        f.write_text(json.dumps(split))
    if external: Path('inputs.json').write_text('{"scene":"test"}')
    for i in range(n):
        np.savez(p/'test'/f'{i:05d}_kappa8.00_SH4.npz',gt_depth=np.r_[0,np.nan,np.ones(126)])
    base=list(range(13))
    def load(files,cols,kind):
        i=int(files[0].name[:5])
        assert kind==target and len(files)==1 and cols[:13]==base
        assert cols[13:] in ([],['ablation_pool_8'],[f'ablation_slot8_{j}' for j in range(1,9)])
        return np.full(128,i+1.),np.full((128,len(cols)),i+1.),[]
    class Model:
        n_iter_=150
        def __init__(self,y,x,m):
            self.seen=set(y)
            assert self.seen==set(x[:,0])
        def get_params(self):return {}
        def predict(self,x):
            assert not self.seen.intersection(x[:,0])
            return x[:,0]
    def score(y,p):
        return dict(pixels=len(y),pearson=1.,mean_rgb_abs_error=float(y.mean()),ause_common_mask=0.)
    mocks=dict(torch=types.SimpleNamespace(from_numpy=lambda x:x),sklearn=types.SimpleNamespace(__version__='mock'),
        PRIMU_regressor=types.SimpleNamespace(train_regressor=Model,load_feature_maps=load,ause_torch=lambda y,p:(0.,)),
        primu_paired_eval=types.SimpleNamespace(BASE=base,beat=lambda s:None,score=score),
        assets=types.SimpleNamespace(atomic_json=lambda f,r:f.write_text(json.dumps(r))))
    with patch.dict(sys.modules,mocks),patch.object(sys,'argv',[str(src),'.']+([target] if external else [])):
        runpy.run_path(str(src))
    a=json.loads(Path(target+'.json' if external else 'paired_results.json').read_text())
    family='lf' if target=='depth' else ('llff' if external else 'mip')
    audit(a,family,'test',target)
    a['labels'][views[0]]['label']='mismatch'
    try:audit(a,family,'test',target)
    except ValueError as e:assert str(e)=='target mismatch'
    else:raise AssertionError('failed to detect mismatched labels')
    assert len(a['folds'])==min(4,n)
    for fold in a['folds'].values():
        assert len(fold)==3
        for model in fold.values():
            assert model['samples']==(126 if target=='depth' else 128)
            assert set(model['rows'])==set(views)-{model['calibration']}
if __name__=='__main__':
    cwd=Path.cwd()
    for spec in [('rgb',5,False),('rgb',3,True),('depth',4,True)]:
        with tempfile.TemporaryDirectory() as d:
            try:
                os.chdir(d)
                test(*spec)
            finally:os.chdir(cwd)
    print('Passed feature, split, label and depth checks')
