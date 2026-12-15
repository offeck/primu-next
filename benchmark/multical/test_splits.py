"""Small synthetic integration test of the split and aggregation logic only."""
import os,sys,json,runpy,tempfile,types
from pathlib import Path
import numpy as np
from unittest.mock import patch
src=Path(__file__).with_name('profile_eval.py').resolve()
def test():
    views=list("ABCD")
    split=dict(train=['source'],held_out=views,scene='test')
    p=Path('PRIMU/feature_maps_kappa8.00_sh4')
    (p/'test').mkdir(parents=True)
    for f in (p/'split_manifest.json',Path('inputs.json'),Path('publisher_manifest.json')):
        f.write_text(json.dumps(split))
    for i in range(4):
        np.savez(p/'test'/f'{i:05d}_kappa8.00_SH4.npz',gt_depth=np.r_[0,np.nan,np.ones(126)])
    def load(files,cols,target):
        i=int(files[0].name[:5])
        return np.full(128,i+1.),np.full((128,len(cols)),i+1.),[]
    class Model:
        def __init__(self,y,x,m):
            self.seen=set(y)
            assert self.seen==set(x[:,0])
        def get_params(self): return {}
        def predict(self,x):
            assert not self.seen.intersection(x[:,0])
            return x[:,0]
    def score(y,p):
        return dict(pearson=1.,mean_rgb_abs_error=float(y.mean()),ause_common_mask=0.)
    mocks=dict(torch=types.SimpleNamespace(from_numpy=lambda x:x),
        sklearn=types.SimpleNamespace(__version__='mock'),
        PRIMU_regressor=types.SimpleNamespace(train_regressor=Model,load_feature_maps=load,ause_torch=lambda y,p:(0.,)),
        primu_paired_eval=types.SimpleNamespace(BASE=list(range(13)),beat=lambda s:None,score=score),
        assets=types.SimpleNamespace(atomic_json=lambda f,r:f.write_text(json.dumps(r))))
    for target in ('rgb','depth'):
        with patch.dict(sys.modules,mocks),patch.object(sys,'argv',[str(src),'.',target]):
            runpy.run_path(str(src))
        a=json.loads(Path(target+'.json').read_text())
        assert [len(x) for x in a['folds'].values()]==[4,6,4]
        for k,folds in a['folds'].items():
            for fold in folds.values():
                for model in fold['models'].values():
                    assert model['samples']==int(k)*(126 if target=='depth' else 128)
                    assert set(model['rows'])==set(views)-set(fold['train'])
if __name__=='__main__':
    cwd=Path.cwd()
    with tempfile.TemporaryDirectory() as d:
        try:
            os.chdir(d)
            test()
        finally:
            os.chdir(cwd)
    print('Passed synthetic calibration, disjointness and depth-mask checks')
