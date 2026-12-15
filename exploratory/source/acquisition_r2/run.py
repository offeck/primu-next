"""Room acquisition pilot. One job, sequential isolated policies, lock, scores."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import torch

from inputs import (Inputs,triangulate,CAL,COHORT,SEEDS,POLICIES,MILESTONES,HERE,
                    atomic_json,digest,require,heartbeat,sha,ROSTER,CAMERAS,IMAGES,W,H,AUDIT_SHA256)
sys.path.insert(0,str(HERE.parent/"refinement"))
from evidence import base, compile_tree, fit_head, maps, Support
from primu_paired_eval import score
from utils.loss_utils import ssim
from utils.sh_utils import RGB2SH

TILED = "4cdd298415e47c54eaca34ac6862e3f0f12874dfdbaea7de448b366e22d3658a"
KEYS = ("_xyz","_features_dc","_features_rest","_opacity","_scaling","_rotation")
PROTOCOL = "acq-room-seed-only-v2"
STAGE = Path(os.environ["STAGE"]).resolve()
WORK = Path(os.environ["WORK"]).resolve()
STOP = False
SEED = 42


def stop():
    if STOP or (STAGE/"STOP").exists():
        raise InterruptedError("acquisition stop")


def signal_stop(*_):
    global STOP
    STOP = True


def beat(message):
    stop()
    heartbeat(message)


def read(path):
    return json.loads(path.read_text())


def save(path, snapshot):
    tmp = path.with_suffix(".pending")
    require(not path.exists() and not tmp.exists(),"checkpoint collision")
    torch.save(snapshot,tmp)
    require(tmp.stat().st_size<16*2**20,"unexpected acquisition snapshot size")
    tmp.replace(path)
    return digest(path)


def params(g):
    return {k:getattr(g,k).detach() for k in KEYS}


def build(p, trainable):
    g = base.GaussianModel(3)
    g.active_sh_degree = 3
    require(set(p)==set(KEYS),"incorrect Gaussian fields")
    n = len(p["_xyz"])
    require(128<=n<=2925 and sum(t.numel() for t in p.values())==n*59 and n*59+10**6<=200_000_000,
            "Gaussian count or cap mismatch")
    for key,v in p.items():
        require(v.shape[0]==n and v.dtype==torch.float32 and torch.isfinite(v).all(),"invalid Gaussian field")
        setattr(g,key,torch.nn.Parameter(v.cuda().contiguous(),requires_grad=trainable))
    return g


def initialize(data):
    xyz,color,info = triangulate(data)
    distances = torch.cdist(xyz,xyz,compute_mode="donot_use_mm_for_euclid_dist")
    distances.fill_diagonal_(torch.inf)
    scale = distances.topk(3,largest=False).values.square().mean(1).clamp_min(1e-7).sqrt()
    n = len(xyz)
    rotations = torch.zeros(n,4,device="cuda")
    rotations[:,0] = 1
    fields = dict(_xyz=xyz,_features_dc=RGB2SH(color)[:,None,:],
                  _features_rest=torch.zeros(n,15,3,device="cuda"),
                  _scaling=scale.log()[:,None].repeat(1,3),_rotation=rotations,
                  _opacity=torch.full((n,1),.1,device="cuda").logit())
    info["fields_sha256"] = {k:sha(v.cpu().contiguous().numpy().tobytes()) for k,v in fields.items()}
    return build(fields,True),info


def context(data, work, out, needs_trees):
    work.mkdir(parents=True,exist_ok=False)
    library = compile_tree(work) if needs_trees else None
    samples = [torch.randperm(H*W,device="cuda",generator=torch.Generator(device="cuda")
               .manual_seed(20261214+j))[:40000].clone() for j in range(4)]
    return SimpleNamespace(pipe=SimpleNamespace(debug=False,compute_cov3D_python=False),
                           dataset=SimpleNamespace(white_background=False),
                           held=data.held,train=data.train,library=library,proofs={},
                           map_parity=None,cal_indices=samples,beat=beat,out=out,
                           zero13=torch.zeros(13,device="cuda"),bg=torch.zeros(3,device="cuda"))


@torch.no_grad()
def representation(c,g,acquired):
    support = [c.train[i] for i in acquired]
    require(all(hasattr(cam,"original_image") for cam in support),"missing acquired image")
    f = base.compute_gaussian_representations(g, Support(support,stop),c.dataset,c.pipe,sh_deg=4,kappa=8.)
    require(all(torch.isfinite(v).all() for v in f.values()),"invalid selected evidence")
    return f


@torch.no_grad()
def choose(c, g, acquired, name, scale, gen):
    pool = [i for i in COHORT if i not in acquired]
    require(all(not hasattr(c.train[i],"original_image") for i in pool),"unselected candidate was opened")
    if name=="random":
        vals = torch.rand(len(pool),generator=gen,device="cuda")
    elif name=="pose":
        centers = torch.stack([cam.camera_center for cam in c.train])
        axes = torch.stack([cam.world_view_transform[:3,2] for cam in c.train])
        axes = torch.nn.functional.normalize(axes,dim=1)
        dist = torch.cdist(centers[pool],centers[acquired])/scale
        angle = (axes[pool]@axes[acquired].T).clamp(-1,1).acos()/torch.pi
        vals = (dist+angle).amin(1)
    else:
        f = representation(c,g,acquired)
        values = []
        if name=="error":
            tree = fit_head(c,g,f,f"rank_{len(acquired)}")
        elif name=="coverage":
            if c.map_parity is None:
                # The check uses a selected image only. No candidate RGB can be accessed.
                camera = c.train[acquired[0]]
                target = base.render_feature_maps(c.dataset,g,c.pipe,f,[camera],sh_deg=4)[0]
                scalar = torch.as_tensor(target["visibility_map_MAXnoAlpha_sh4"],device="cuda")
                ours = coverage(c,g,f,camera)
                require(torch.allclose(ours,scalar,rtol=2e-4,atol=2e-5),"coverage parity failure")
                c.map_parity = float((ours-scalar).abs().max())
        else:
            raise RuntimeError("unknown policy")
        for j,i in enumerate(pool):
            if j%8==0:
                beat(f"rank {name} acquired {len(acquired)} candidate {j}/{len(pool)}")
            cam = c.train[i]
            if name=="coverage":
                values.append(-coverage(c,g,f,cam).mean())
            else:
                values.append(tree(maps(c,g,f,cam)).mean())
        vals = torch.stack(values)
    require(torch.isfinite(vals).all() and len(vals)==len(pool),"nonfinite or missing ranking")
    return pool[int(vals.argmax())], dict(candidates=pool,scores=vals.tolist())


def coverage(c,g,bank,cam):
    d = g.get_xyz-cam.camera_center
    d = d/d.norm(dim=1,keepdim=True)
    colors = base.eval_sh(4,bank["visibility"][:,:,1].unsqueeze(1),d)
    return base.render(cam,g,c.pipe,c.bg[:1],override_color=colors.contiguous())["render"].mean(0)


@torch.no_grad()
def check_state(g,opt,step,stable):
    flags = []
    require(len(opt.state)==6 and [getattr(g,k).data_ptr() for k in KEYS]==stable,
            "state or topology changed")
    for k in KEYS:
        v = getattr(g,k)
        a = opt.state[v]
        flags += [torch.isfinite(v).all(),torch.isfinite(a["exp_avg"]).all(),
                  torch.isfinite(a["exp_avg_sq"]).all(),(a["exp_avg_sq"]>=0).all(),
                  a["step"].to("cuda")==step]
    flags += [torch.isfinite(g.get_scaling).all(),(g.get_scaling>0).all(),
              (g._rotation.norm(dim=1)>1e-8).all()]
    require(torch.stack(flags).all(),"nonfinite optimization state or wrong step")


def train_round(c,g,opt,selected,gen,rows,stable):
    duration = 500 if len(selected)==4 else 125
    stack = []
    for _ in range(duration):
        stop()
        if not stack:
            stack = torch.randperm(len(selected),device="cuda",generator=gen).tolist()
        i = selected[stack.pop()]
        cam = c.train[i]
        opt.zero_grad(set_to_none=True)
        rgb = base.render(cam,g,c.pipe,c.bg)["render"]
        gt = cam.original_image.detach()
        l1 = (rgb-gt).abs().mean()
        sim = ssim(rgb,gt)
        loss = .8*l1+.2*(1-sim)
        require(torch.isfinite(loss),"nonfinite training loss")
        loss.backward()
        norm = torch.stack([getattr(g,k).grad.norm() for k in KEYS]).norm()
        require(torch.isfinite(norm) and norm>0,"invalid scene gradient")
        opt.step()
        step = len(rows)+1
        rows.append(dict(step=step,count=len(selected),source=i,l1=float(l1.detach()),
                         ssim=float(sim.detach()),loss=float(loss.detach()),gradient=float(norm)))
        if step==1 or step%25==0:
            check_state(g,opt,step,stable)
            beat(f"acquisition scene step {step}, views {len(selected)}")
    require(len(rows)==125*len(selected),"mismatched update budget")


def select_policy(name, out):
    torch.manual_seed(SEED)
    folder = out/name
    folder.mkdir(exist_ok=False)
    data = Inputs(WORK/("acq_"+name),beat)
    # The first policy preserves every seed observation before opening any photograph.
    audit = out/"seed_audit.json"
    if name==POLICIES[0]:
        with audit.open("xb") as f:
            f.write(data.audit)
    require(audit.is_file() and not audit.is_symlink() and digest(audit)==AUDIT_SHA256
            and audit.read_bytes()==data.audit,"nonidentical seed metadata before acquisition")
    c = context(data, data.path/"cuda",folder,name=="error")
    training_rng = torch.Generator(device="cuda").manual_seed(SEED)
    choice_rng = torch.Generator(device="cuda").manual_seed(SEED+1000)
    data.selected.extend(SEEDS)
    atomic_json(folder/"seeds.json",dict(indices=list(SEEDS),names=[c.train[i].image_name for i in SEEDS]))
    for i in SEEDS:
        data.acquire("source",i)
    for i in CAL:
        data.acquire("cal",i)
    g, initial = initialize(data)
    if name!=POLICIES[0]:
        require(read(out/POLICIES[0]/"initial.json")==initial,
                "changed eligible tracks, geometry, colors or initial model")
    xyz0 = g.get_xyz.detach().clone()
    scale = initial["seed_baseline"]
    lrs = [1.6e-4*scale,.0025,.000125,.05,.005,.001]
    opt = torch.optim.Adam([dict(params=[getattr(g,k)],name=k,lr=v) for k,v in zip(KEYS,lrs)],
                           lr=0.,eps=1e-15,betas=(.9,.999),fused=True)
    stable = [getattr(g,k).data_ptr() for k in KEYS]
    rows,decisions,models = [],[],[]
    atomic_json(folder/"initial.json",initial)
    started = time.monotonic()
    try:
        for count in range(4,21):
            beat(f"{name} policy stage {count}")
            if count!=4:
                t = time.monotonic()
                winner, ranking = choose(c,g,data.selected,name,scale,choice_rng)
                require(winner not in data.selected and winner in COHORT,"bad selection")
                decision = dict(previous=list(data.selected),choice=winner,ranking=ranking,
                                at_step=len(rows),seconds=time.monotonic()-t)
                # Publish the choice before requesting its image bytes.
                atomic_json(folder/f"decision_{count:02d}.json",decision)
                decisions.append(decision)
                data.selected.append(winner)
                data.acquire("source",winner)
            require(count==len(data.selected),"incorrect acquisition dose")
            train_round(c,g,opt,data.selected,training_rng,rows,stable)
            atomic_json(folder/"training_progress.json",rows)
            if count in MILESTONES:
                require((g.get_xyz-xyz0).norm().item()>0,"scene never updated")
                path = folder/f"student_{count:02d}.pt"
                record = dict(policy=name,count=count,steps=len(rows),selected=list(data.selected),
                              budget=count+len(CAL),gaussians=len(g.get_xyz))
                pin = save(path,dict(meta=record,params=params(g)))
                models.append(dict(meta=record,path=path.name,sha256=pin))
        require(len(models)==5 and len(rows)==2500 and len(data.log)==24,"incomplete acquisition")
        require(all(v["role"]!="test" for v in data.log),"premature test access")
        stop()
        atomic_json(folder/"selected.json",dict(protocol=PROTOCOL,seed=SEED,policy=name,
            initial=initial,cal=list(CAL),selected=data.selected,log=data.log,models=models,
            decisions=decisions,learning_rates=dict(zip(KEYS,lrs)),update_count=len(rows),
            elapsed_sec=time.monotonic()-started,ranking_seconds=sum(d["seconds"] for d in decisions),
            tree_parity=c.proofs,map_parity=c.map_parity,peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),transfer_bytes=data.archive.total,
            train_progress_sha256=digest(folder/"training_progress.json")))
    except InterruptedError:
        save(folder/"interrupted.pt",dict(complete=False,params=params(g),optimizer=opt.state_dict(),
             training_rng=training_rng.get_state(),choice_rng=choice_rng.get_state(),rows=rows,
             selected=data.selected,decisions=decisions,images=data.log,models=models,
             global_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
        raise
    finally:
        data.close()


def freeze_all(out):
    audit = out/"seed_audit.json"
    require(audit.is_file() and not audit.is_symlink() and digest(audit)==AUDIT_SHA256,
            "seed audit changed after selection")
    audit_summary = read(audit)["summary"]
    manifest = {}
    common = None
    opened = {}
    for name in POLICIES:
        folder = out/name
        record = read(folder/"selected.json")
        require(record["policy"]==name and record["protocol"]==PROTOCOL and record["seed"]==SEED
                and record["update_count"]==2500 and record["cal"]==list(CAL),"policy rollout incomplete")
        if common is None:
            common = record["initial"]
        require(record["initial"]==common==read(folder/"initial.json")
                and common["seed_audit_sha256"]==AUDIT_SHA256 and common["track_summary"]==audit_summary
                and common["raw_shared"]==3099 and common["joined"]==2925 and 128<=common["valid"]<=2925,
                "initial geometry/color or track roster mismatch")
        selected = record["selected"]
        require(len(selected)==len(set(selected))==20 and selected[:4]==list(SEEDS)
                and set(selected)<=set(COHORT) and len(record["decisions"])==16,"wrong policy dose")
        reads = record["log"]
        require([(v["role"],v["index"]) for v in reads] ==
                [("source",i) for i in SEEDS]+[("cal",i) for i in CAL]+[("source",i) for i in selected[4:]],
                "unexpected RGB access sequence")
        for r in reads:
            require(opened.setdefault(r["name"],r["sha256"])==r["sha256"],"inconsistent RGB identity")
        for j,r in enumerate(record["decisions"],4):
            require(r==read(folder/f"decision_{j+1:02d}.json")
                    and r["previous"]==selected[:j] and r["choice"]==selected[j]
                    and r["at_step"]==j*125,"missing committed selection")
            ranking = r["ranking"]
            require(ranking["candidates"]==[i for i in COHORT if i not in selected[:j]]
                    and len(ranking["scores"])==len(ranking["candidates"])
                    and ranking["candidates"][ranking["scores"].index(max(ranking["scores"]))]
                    ==r["choice"],"selector differs from recorded ranking")
        progress = folder/"training_progress.json"
        log = read(progress)
        require(record["train_progress_sha256"]==digest(progress) and len(log)==2500,
                "training history changed")
        for j,r in enumerate(log):
            count = max(4,j//125+1)
            require(r["step"]==j+1 and r["count"]==count and r["source"] in selected[:count],
                    "source exposure or step mismatch")
        require(len(record["models"])==5,"incomplete model series")
        for count, model in zip(MILESTONES,record["models"]):
            expected = dict(policy=name,count=count,steps=count*125,selected=selected[:count],
                            budget=count+4,gaussians=common["valid"])
            require(model["meta"]==expected and model["path"]==f"student_{count:02d}.pt"
                    and digest(folder/model["path"])==model["sha256"],"milestone mismatch")
        manifest[name] = dict(selected_sha256=digest(folder/"selected.json"),models=record["models"])
    lock = dict(protocol=PROTOCOL,policies=manifest,initial=common,opened=opened,
                seed_audit_sha256=AUDIT_SHA256,
                source_sha256=os.environ["BOOKING_SOURCE_SHA256"],cohort=COHORT,seed=SEED,
                test_images_read=0,cameras_sha256=CAMERAS,extrinsics_sha256=IMAGES,roster_sha256=ROSTER)
    path = out/"selection_lock.json"
    atomic_json(path,lock)
    return lock,digest(path)


@torch.no_grad()
def score_all(out,lock,pin):
    beat("all selection locks verified")
    data = Inputs(WORK/"acq_score",beat)
    audit = out/"seed_audit.json"
    require(lock["seed_audit_sha256"]==AUDIT_SHA256==digest(audit)
            and not audit.is_symlink() and audit.read_bytes()==data.audit
            and lock["initial"]["track_summary"]==data.track_summary,
            "changed seed metadata before locked evaluation")
    c = context(data,data.path/"cuda",out,True)
    require(digest(out/"selection_lock.json")==pin,"selection lock changed")
    for i in CAL:
        data.acquire("cal",i)
    data.selected = sorted({i for r in lock["policies"].values() for i in r["models"][-1]["meta"]["selected"]})
    for i in data.selected:
        data.acquire("source",i)
    require({v["name"]:v["sha256"] for v in data.log}==lock["opened"],"inconsistent input replay")
    require(digest(out/"selection_lock.json")==pin,"selection lock changed")
    data.test_allowed = True
    for i in range(len(data.held)):
        if i not in CAL:
            data.acquire("test",i)
    report = dict(protocol=PROTOCOL,selection_lock_sha256=pin,policies={},
                  labels=data.log,train=[v.image_name for v in data.train],
                  held_out=[v.image_name for v in data.held],calibration=list(CAL),
                  measured_test_count=35,lpips="unavailable, no qualified weights",
                  transfer_bytes=data.archive.total)
    for name,run in lock["policies"].items():
        folder = out/name
        require(digest(folder/"selected.json")==run["selected_sha256"],"selection record changed")
        report["policies"][name] = {}
        for record in run["models"]:
            t = time.monotonic()
            path = folder/record["path"]
            require(digest(path)==record["sha256"],"model changed")
            snap = torch.load(path,weights_only=True,map_location="cuda")
            require(snap["meta"]==record["meta"],"milestone receipt differs")
            model = build(snap["params"],False)
            count = snap["meta"]["count"]
            beat(f"posthoc {name} {count}")
            c.out = folder/f"posthoc_{count:02d}"
            c.out.mkdir(exist_ok=False)
            f = representation(c,model,snap["meta"]["selected"])
            tree = fit_head(c,model,f,"posthoc")
            scores = {}
            for i,cam in enumerate(data.held):
                if i in CAL:
                    continue
                beat(f"score locked {name} {count} camera {i}")
                rgb = base.render(cam,model,c.pipe,c.bg)["render"]
                target = cam.original_image
                diff = rgb-target
                pred = tree(maps(c,model,f,cam))
                row = score(diff.abs().mean(0).flatten(),pred)
                row.update(psnr=float(-10*torch.log10(diff.square().mean(dtype=torch.float64))),
                           ssim=float(ssim(rgb,target)))
                scores[cam.image_name] = row
            require(len(scores)==35,"missing scores")
            means = {}
            for metric in ("psnr","ssim","ause_common_mask","pearson"):
                v = [r[metric] for r in scores.values()]
                means[metric] = None if None in v else sum(v)/len(v)
            report["policies"][name][str(count)] = dict(meta=record["meta"],per_camera=scores,
                  means=means,tree_parity=c.proofs["posthoc"],seconds=time.monotonic()-t)
            atomic_json(out/"rolling_results.json",report)
            del f,tree,snap,model
    require(digest(out/"selection_lock.json")==pin,"selection lock changed")
    report.update(map_parity=c.map_parity,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    data.close()
    return report


def main(args):
    require(os.environ.get("BOOKING_SOURCE_SHA256") and os.environ.get("PBS_JOBID")
            and args.output.resolve().parent==STAGE and torch.cuda.device_count()==1
            and torch.cuda.get_device_capability()==(7,0),"scheduled V100 and private stage required")
    require(read(STAGE/"binding.json")["status"]=="COMPLETE_PHYSICAL_SET_VERIFIED"
            and all(read(STAGE/"abi_recheck.json")[k] for k in ("raster","backproject","ssim"))
            and digest(base.__file__)==TILED,"binding or ABI mismatch")
    out = args.output
    if args.select:
        require(not (out/"selection_lock.json").exists(),"selection already locked")
        select_policy(args.select,out)
        return
    start = time.monotonic()
    out.mkdir(exist_ok=False)
    for name in POLICIES:
        beat("start isolated "+name)
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--output",str(out),
                        "--select",name],check=True)
    beat("freeze all selection histories")
    lock,pin = freeze_all(out)
    result = score_all(out,lock,pin)
    require(digest(out/"seed_audit.json")==lock["seed_audit_sha256"]==AUDIT_SHA256,
            "seed membership changed during evaluation")
    result.update(seed_audit_sha256=AUDIT_SHA256)
    result.update(seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  cuda=torch.version.cuda,job=os.environ["PBS_JOBID"],source_sha256=os.environ["BOOKING_SOURCE_SHA256"])
    atomic_json(out/"results.json",result)
    hashes = {str(f.relative_to(out)):digest(f) for f in sorted(out.rglob("*")) if f.is_file()}
    atomic_json(out/"artifacts.json",hashes)
    stop()
    (out/"COMPLETE").write_text("complete\n")
    heartbeat("acquisition complete")


if __name__=="__main__":
    signal.signal(signal.SIGTERM,signal_stop)
    signal.signal(signal.SIGINT,signal_stop)
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--select",choices=POLICIES,help=argparse.SUPPRESS)
    main(p.parse_args())
