"""Mechanically tile official PRIMU's GPU sums/maxima without changing their order."""
import ast
import sys
from pathlib import Path

OLD = """        if sh_deg > 0:
            pdf_vals = vmf_pdf_batch(dir_pp_normalized, sample_points).reshape((-1,)+theta.shape)
            pdf_vals = pdf_vals.unsqueeze(-1)
        else:
            # ablation of direction dipendence
            pdf_vals = 1.0
        f_error += bp_error_scalars.reshape(-1,1,1,6) * pdf_vals
        f_visibility = torch.maximum(f_visibility, bp_visibility_scalars.reshape(-1,1,1,6) * pdf_vals)
        torch.cuda.empty_cache()
"""
NEW = """        if sh_deg > 0:
            for lo in range(0, means3D.shape[0], 32768):
                hi = min(lo + 32768, means3D.shape[0])
                pdf_vals = vmf_pdf_batch(dir_pp_normalized[lo:hi], sample_points[lo:hi]).reshape((-1,)+theta.shape)
                pdf_vals = pdf_vals.unsqueeze(-1)
                f_error[lo:hi] += bp_error_scalars[lo:hi].reshape(-1,1,1,6) * pdf_vals
                torch.maximum(f_visibility[lo:hi], bp_visibility_scalars[lo:hi].reshape(-1,1,1,6) * pdf_vals, out=f_visibility[lo:hi])
        else:
            f_error += bp_error_scalars.reshape(-1,1,1,6)
            torch.maximum(f_visibility, bp_visibility_scalars.reshape(-1,1,1,6), out=f_visibility)
        if i % 4 == 0:
            path = os.environ.get("PRIMU_HEARTBEAT")
            if path:
                p = Path(path)
                temp = p.with_name(p.name + ".tmp")
                temp.write_text(f"SH4 training view {i+1}/{len(viewpoint_stack)}\\n")
                temp.replace(p)
        torch.cuda.empty_cache()
"""
def main(path):
    p=Path(path)
    s=p.read_text()
    if s.count(OLD)!=1 or s.count("import torch\n")!=1:
        raise RuntimeError("pinned upstream anchor differs; refuse to patch")
    t=s.replace("import torch\n","import torch\nimport os\n",1).replace(OLD,NEW,1)
    ast.parse(t)
    p.write_text(t)

def parity():
    import torch
    torch.manual_seed(7)
    d="cuda"
    v=torch.randn(79,3,device=d)
    pts=torch.randn(3,60,device=d).expand(79,-1,-1)
    err=torch.zeros((79,6,10,6),device=d); vis=torch.zeros_like(err)
    et=torch.zeros_like(err); vt=torch.zeros_like(err)
    def pdf(a,b):
        return torch.exp(8*(torch.einsum("bdc,bd->bc",b,a)-1)).reshape(-1,6,10,1)
    for k in range(7):
        a,b=torch.rand(2,79,6,device=d)
        vv=v.roll(k,0)
        f=pdf(vv,pts)
        err+=a[:,None,None,:]*f
        vis=torch.maximum(vis,b[:,None,None,:]*f)
        for lo in range(0,79,17):
            hi=min(79,lo+17)
            g=pdf(vv[lo:hi],pts[lo:hi])
            et[lo:hi]+=a[lo:hi,None,None,:]*g
            torch.maximum(vt[lo:hi],b[lo:hi,None,None,:]*g,out=vt[lo:hi])
    if not (torch.allclose(err,et,rtol=1e-6,atol=1e-6) and torch.allclose(vis,vt,rtol=1e-6,atol=1e-6)):
        raise RuntimeError("tiled versus reference SH4 accumulators fail parity")
    print("SH4 tiled sum/max CUDA parity passed",flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--parity": parity()
    else: main(sys.argv[1])
