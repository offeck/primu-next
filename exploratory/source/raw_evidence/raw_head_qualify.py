"""Scheduled finite-gradient and set-symmetry gates for raw-evidence heads."""
from pathlib import Path
import argparse
import hashlib
import os
import torch
from raw_backend import save_json, beat
from raw_data import flat_features, summary_features
from raw_models import build_head

def file_pins():
    root = Path(__file__).parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ("raw_data.py","raw_models.py","raw_head_qualify.py")}

def qualify(path):
    if not os.environ.get("PBS_JOBID") or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Scheduled single-CUDA qualification required")
    torch.manual_seed(431)
    N,R,V,Q = 12,4,8,4
    raw = torch.rand((N,R,V,Q,8), device="cuda")
    mask = torch.rand((N,R,V,Q), device="cuda") > .25
    mask[0] = False
    raw[...,2] = raw[...,0]*raw[...,1]
    raw[...,6:] = torch.randn((N,R,V,Q,2), device="cuda")
    raw *= mask[...,None]
    ray = torch.rand((N,R,8), device="cuda")
    ray[...,0] *= .1
    ray[...,2] = ray[...,0]*ray[...,1]
    ray_mask = torch.ones((N,R), device="cuda", dtype=torch.bool)
    ray_mask[0] = False
    ray *= ray_mask[...,None]
    data = {"raw":raw,"geometry":torch.randn((N,R,V,10),device="cuda"),
            "probe_mask":mask,"view_mask":mask.any(-1),"ray":ray,"ray_mask":ray_mask,
            "global":torch.rand((N,9),device="cuda")}
    label = torch.linspace(.01,.3,N,device="cuda")
    if not (torch.isfinite(flat_features(data)).all() and torch.isfinite(summary_features(data)).all()):
        raise AssertionError("Raw fixed-width/summary feature gate failed")
    checks = []
    for kind in ("flat_mlp","view_attention","footprint_attention","ray_attention"):
        beat("RAW_HEAD_GATE " + kind)
        model = build_head(kind,data)
        pred = model(data)
        if pred.shape != (N,) or not torch.isfinite(pred).all() or bool((pred<0).any()):
            raise AssertionError("Finite nonnegative/all-missing output gate failed")
        ((pred-label)**2).mean().backward()
        gradients = [p.grad for p in model.parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in gradients):
            raise AssertionError("Missing or nonfinite head gradient")
        if not any(bool((g!=0).any()) for g in gradients):
            raise AssertionError("Head has no learning gradient")
        symmetry = []
        if kind != "flat_mlp":
            order = torch.randperm(V,device="cuda")
            changed = dict(data)
            for key in ("raw","geometry","probe_mask","view_mask"):
                changed[key] = data[key].index_select(2,order)
            if not torch.allclose(pred,model(changed),rtol=2e-5,atol=2e-6):
                raise AssertionError("View set order invariance failed")
            symmetry.append("view")
            order = torch.randperm(R,device="cuda")
            changed = dict(data)
            for key in ("raw","geometry","probe_mask","view_mask","ray","ray_mask"):
                changed[key] = data[key].index_select(1,order)
            if not torch.allclose(pred,model(changed),rtol=2e-5,atol=2e-6):
                raise AssertionError("Stored-weight ray order invariance failed")
            symmetry.append("ray, with native depth retained as a feature")
        if kind == "footprint_attention":
            order = torch.randperm(Q,device="cuda")
            changed = dict(data)
            changed["raw"] = data["raw"].index_select(3,order)
            changed["probe_mask"] = data["probe_mask"].index_select(3,order)
            if not torch.allclose(pred,model(changed),rtol=2e-5,atol=2e-6):
                raise AssertionError("Footprint set order invariance failed")
            symmetry.append("footprint")
        # Reloaded heads must use the saved training normalization, never test moments.
        reloaded = build_head(kind,data,fit_normalizer=False)
        reloaded.load_state_dict(model.state_dict(),strict=True)
        if not torch.equal(pred,reloaded(data)):
            raise AssertionError("Saved normalization/head reload parity failed")
        checks.append({"kind":kind,"parameters":sum(p.numel() for p in model.parameters()),
                       "finite_gradients":True,"all_missing_finite":True,"symmetries":symmetry,
                       "reload_exact":True})
        del model,reloaded
    save_json(path,{"status":"qualified","scope":"engineering only","source_pins":file_pins(),"checks":checks})
    beat("RAW_HEAD_QUALIFICATION_PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    qualify(p.parse_args().output)
