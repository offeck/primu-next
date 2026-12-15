"""Detached PRIMU evidence and checked CUDA prediction of the pinned tree head."""
import ctypes
import hashlib
import os
import pickle
import subprocess
from pathlib import Path
import torch

import PRIMU_create_feature_maps as base
import PRIMU_regressor as ref
from primu_paired_eval import BASE, CAL


def check(ok, note):
    if not ok:
        raise RuntimeError(note)


def compile_tree(work):
    src = Path(__file__).with_name("hgb.cu")
    so = work/"refine_hgb.so"
    check(not so.exists() and torch.cuda.get_device_capability()==(7,0), "need fresh V100 working area")
    subprocess.run(["nvcc","-O3","-arch=sm_70","--shared","-Xcompiler","-fPIC",
                    str(src),"-o",str(so)],timeout=120,check=True)
    lib = ctypes.CDLL(str(so))
    lib.predict_hgb.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int, ctypes.c_int,
                                                      ctypes.c_double, ctypes.c_void_p]
    lib.predict_hgb.restype = ctypes.c_int
    return lib


class Tree:
    def __init__(self, model, lib):
        self.lib = lib
        self.bias = float(model._baseline_prediction.item())
        nodes, data, offsets = [], [], []
        check(model.n_iter_ == 150 and model.n_features_in_ == 13, "unexpected HGB shape")
        for stage in model._predictors:
            check(len(stage)==1, "scalar regression required")
            tree = stage[0].nodes
            start = len(nodes)
            offsets.append(start)
            for i, node in enumerate(tree):
                check(not node["is_categorical"], "numeric HGB required")
                if node["is_leaf"]:
                    nodes.append([-1,0,0])
                    data.append([0.,float(node["value"])])
                else:
                    f,l,r = (int(node[k]) for k in ("feature_idx","left","right"))
                    check(0<=f<13 and i<l<len(tree) and i<r<len(tree), "tree child/feature mismatch")
                    nodes.append([f,start+l,start+r])
                    data.append([float(node["num_threshold"]),0.])
        check(len(nodes)<=150*61, "unexpected number of HGB nodes")
        self.starts = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        self.nodes = torch.tensor(nodes, dtype=torch.int32, device="cuda")
        self.data = torch.tensor(data, dtype=torch.float64, device="cuda")
        check(torch.isfinite(self.data).all(), "nonfinite learned tree")

    def __call__(self, x):
        check(x.is_cuda and x.is_contiguous() and x.dtype==torch.float32 and x.ndim==2
              and x.shape[1]==13 and 0<len(x)<=2_000_000 and torch.isfinite(x).all(),
              "invalid HGB feature matrix")
        result = torch.empty(len(x), dtype=torch.float64, device="cuda")
        ptrs = [z.data_ptr() for z in (x,self.starts,self.nodes,self.data,result)]
        status = self.lib.predict_hgb(*ptrs, len(x), len(self.starts), self.bias,
                                      torch.cuda.current_stream().cuda_stream)
        check(status==0 and torch.isfinite(result).all(), "GPU HGB inference failed")
        return result


class Support:
    def __init__(self, cameras, stop):
        self.cams, self.stop = cameras, stop

    def getTrainCameras(self): return self
    def copy(self): return self
    def __len__(self): return len(self.cams)

    def __getitem__(self, i):
        self.stop()
        return self.cams[i]


@torch.no_grad()
def features(ctx, model, ids, old=None):
    cameras = [ctx.train[i] for i in ids]
    check(len(cameras)==len(set(ids)) and len(cameras) in (136,272), "invalid support")
    f = base.compute_gaussian_representations(model, Support(cameras,ctx.stop),ctx.dataset,
                                               ctx.pipe,sh_deg=4,kappa=8.)
    for k in ("visibility","error","fov_counter"):
        shape = (ctx.n,) if k=="fov_counter" else (ctx.n,25,6)
        check(f[k].shape==shape and not f[k].requires_grad, "feature row alignment lost")
        if old is not None:
            check(old[k].shape==shape, "EMA support changed")
            f[k].lerp_(old[k],.5)
        for part in f[k].split(65536):
            check(torch.isfinite(part).all(), "nonfinite PRIMU state")
    return f


@torch.no_grad()
def maps(ctx, model, bank, camera):
    d = model.get_xyz-camera.camera_center
    d = d/d.norm(dim=1,keepdim=True)
    values = [base.eval_sh(4,bank[k].transpose(1,2),d) for k in ("visibility","error")]
    packed = torch.cat((values[0],bank["fov_counter"][:,None],values[1]),dim=1).contiguous()
    rendered = base.render(camera,model,ctx.pipe,ctx.zero13,override_color=packed)["render"]
    check(rendered.shape==(13,camera.image_height,camera.image_width) and torch.isfinite(rendered).all(),
          "invalid multichannel render")
    result = rendered.permute(1,2,0).contiguous().view(-1,13)
    if ctx.map_parity is None:
        # Only the first calibration image is used to qualify the packing.
        check(camera is ctx.held[CAL[0]], "map smoke must use calibration only")
        scalar = base.render_feature_maps(ctx.dataset,model,ctx.pipe,bank,[camera],sh_deg=4)[0]
        expected = torch.stack([torch.as_tensor(scalar[name],device="cuda") for name in BASE],dim=-1)
        expected = expected.reshape(-1,13)
        check(torch.allclose(result,expected,rtol=2e-4,atol=2e-5), "13-channel scalar parity failed")
        ctx.map_parity = float((result-expected).abs().max())
    return result


@torch.no_grad()
def fit_head(ctx, model, bank, tag):
    xx, yy = [], []
    for j,i in enumerate(CAL):
        ctx.beat("calibration "+tag+" "+str(i))
        camera = ctx.held[i]
        x = maps(ctx,model,bank,camera)
        rgb = base.render(camera,model,ctx.pipe,ctx.bg)["render"]
        y = (rgb-camera.original_image).abs().mean(0).flatten()
        ix = ctx.cal_indices[j]
        xx.append(x[ix])
        yy.append(y[ix])
    x,y = torch.cat(xx).contiguous(),torch.cat(yy)
    check(x.shape==(160000,13) and torch.isfinite(y).all() and y.mean()>0,
          "calibration target mismatch")
    # Keep the author's exact CPU-only HGB implementation. All full-view
    # inference, label arithmetic, rasterization, sorting and training use CUDA.
    reg = ref.train_regressor(y.cpu().numpy(),x.cpu().numpy(),"hgbr")
    tree = Tree(reg,ctx.library)
    probe = x[::31].contiguous()
    cpu = torch.as_tensor(reg.predict(probe.cpu().numpy()),device="cuda",dtype=torch.float64)
    gpu = tree(probe)
    check(torch.allclose(cpu,gpu,rtol=1e-10,atol=1e-12), "CPU/CUDA HGB parity failed")
    ctx.proofs[tag] = dict(rows=len(probe),max_abs=float((cpu-gpu).abs().max()),nodes=len(tree.nodes))
    if tag=="posthoc":
        with (ctx.out/"posthoc.pkl").open("xb") as file:
            pickle.dump(reg,file)
    return tree


@torch.no_grad()
def percentile(values):
    sorted_values, order = values.flatten().sort(stable=True)
    _, inverse, sizes = torch.unique_consecutive(sorted_values, return_inverse=True,return_counts=True)
    rank = (sizes.cumsum(0).double() - .5*sizes.double())/len(order)
    out = torch.empty(len(order),dtype=torch.float32,device="cuda")
    out[order] = (.5+rank[inverse]).float()
    check(not out.requires_grad and out.min()>=.5 and out.max()<=1.5
          and (out.mean()-1).abs()<2e-6, "invalid detached weights")
    return out


@torch.no_grad()
def guidance(ctx, block, camera_ids):
    # The current cross-fit EMA state remains untouched until both folds finish.
    model = ctx.teacher if ctx.teacher is not None else ctx.student
    weights = {}
    next_banks = {}
    for fold in (0,1):
        ids = [i for i in camera_ids if i%2==fold]
        support = [i for i in range(len(ctx.train)) if i%2!=fold]
        check(not set(ids).intersection(support), "source camera leaked into its evidence")
        label = f"block{block}_fold{fold}"
        ctx.beat("SH4 "+label)
        bank = features(ctx,model,support,ctx.banks.get(fold))
        tree = fit_head(ctx,model,bank,label)
        for j,i in enumerate(ids):
            if j%4==0:
                ctx.beat(f"weights {label} {j}/{len(ids)}")
            camera = ctx.train[i]
            w = percentile(tree(maps(ctx,model,bank,camera)))
            check(ctx.arm!="shuffled","cannot regenerate the frozen control in the shuffled arm")
            if ctx.arm=="fixed":
                ctx.weight_hashes[str(i)] = hashlib.sha256(w.cpu().numpy().tobytes()).hexdigest()
            weights[i] = w.view(camera.image_height,camera.image_width)
        if ctx.arm=="feature_ema":
            next_banks[fold] = bank
        del bank,tree
    check(set(weights)==set(camera_ids),"guidance incomplete")
    return weights, next_banks
