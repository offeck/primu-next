"""Fixed Gaussian ids and real end-to-end rendering updates, one scheduled arm per invocation."""
import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn.functional import normalize

from arguments import ModelParams, PipelineParams
from utils.loss_utils import ssim
from evidence import base, check, features, fit_head, guidance, maps, compile_tree, percentile
from primu_paired_eval import CAL, score

ARMS = ("untouched","plain","shuffled","fixed","refreshed","feature_ema","teacher_ema")
N = 1593376
COUNT = 94009184
SEED = 42
STEPS = 1000
BLOCK = 250
KEYS = ("_xyz","_features_dc","_features_rest","_opacity","_scaling","_rotation")
PROBES = (0,1,68,69,136,137,204,205)
PLY = "7db92776b7ee8818866c00de62e1102dde344b5e83abf107e20accd88e2d9201"
DATA = "7c83987829328c7a13b2e984849eed58fce711cb25d0d5fae38d3d39fdeb265e"
TILED = "4cdd298415e47c54eaca34ac6862e3f0f12874dfdbaea7de448b366e22d3658a"
STAGE = Path(os.environ["STAGE"])
HEARTBEAT = Path(os.environ["PRIMU_HEARTBEAT"])
STOP = False
GIB = 1024**3


def terminate(*_):
    global STOP
    STOP = True


def stop():
    if STOP or (STAGE/"STOP").exists():
        raise InterruptedError("STOP or termination requested")


def pulse(message):
    t = HEARTBEAT.with_name(HEARTBEAT.name+".refine.tmp")
    t.write_text(message+"\n")
    t.replace(HEARTBEAT)


def beat(message):
    stop()
    pulse(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while b := f.read(2**20):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def record(path, value):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


class Writer:
    def __init__(self, path, limit):
        self.path, self.limit = path, limit

    def write(self, data):
        block = memoryview(data)
        for i in range(0,len(block),32*2**20):
            self.file.write(block[i:i+32*2**20])
            n = self.file.tell()
            check(n <= self.limit, "checkpoint size bound exceeded")
            if n-self.progress >= 64*2**20:
                self.progress = n
                pulse(f"writing {self.path.name} bytes {n}")
        return len(block)

    def flush(self):
        self.file.flush()

    def save(self, payload):
        pulse("begin "+self.path.name)
        tmp = self.path.with_suffix(".pending")
        check(not self.path.exists(), "refuse checkpoint overwrite")
        self.progress = 0
        with tmp.open("xb") as f:
            self.file = f
            torch.save(payload,self)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)
        pulse("complete "+self.path.name)


def tensors(g):
    return {k:getattr(g,k).detach() for k in KEYS}


def ids(g):
    return [(id(getattr(g,k)),getattr(g,k).data_ptr(),tuple(getattr(g,k).shape)) for k in KEYS]


@torch.no_grad()
def check_state(c):
    checks = []
    check(ids(c.student)==c.ids, "Gaussian identity changed")
    for g in (c.student,c.teacher):
        if g is None:
            continue
        check(g.active_sh_degree==3 and sum(p.numel() for p in tensors(g).values())==COUNT,
              "scene activation changed")
        checks.extend(torch.isfinite(p).all() for p in tensors(g).values())
        checks += [torch.isfinite(g.get_scaling).all(),(g.get_scaling>0).all(),
                   (g._rotation.norm(dim=1)>1e-8).all()]
        if g is c.teacher:
            checks.append((g._rotation.norm(dim=1)-1).abs().max()<1e-5)
    if c.step:
        check(len(c.opt.state)==6, "incomplete Adam state")
        for group in c.opt.param_groups:
            a = c.opt.state[group["params"][0]]
            for key in ("exp_avg","exp_avg_sq"):
                checks.append(torch.isfinite(a[key]).all())
            checks += [(a["exp_avg_sq"]>=0).all(), a["step"].to("cuda")==c.step]
    check(torch.stack(checks).all().item(),"nonfinite/invalid scene or optimizer state")


def setup(args):
    import sklearn
    then = time.monotonic()
    work = Path(os.environ["WORK"]).resolve()
    check(os.environ.get("PBS_JOBID") and os.environ.get("BOOKING_SOURCE_SHA256")
          and torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0),
          "scheduled single V100 required")
    check(work in args.model.resolve().parents and work in args.data.resolve().parents
          and args.output.resolve().parent==STAGE.resolve(), "use stage and job-local inputs only")
    check(torch.cuda.mem_get_info()[0]>=28*GIB, "insufficient GPU memory")
    binding = read(STAGE/"binding.json")
    check(binding["status"]=="COMPLETE_PHYSICAL_SET_VERIFIED" and binding["physical_family"]=="V100",
          "expected qualified binding")
    abi = read(STAGE/"abi_recheck.json")
    check(all(abi[k] for k in ("raster","backproject","ssim","knn","linear_pool_parity")),
          "missing native smoke")
    verification = read(STAGE/"input_verification.json")
    check(verification["status"]=="NATIVE_ROOM_SOURCE_VERIFIED" and verification["ply_sha256"]==PLY
          and verification["dataset_file_map_sha256"]==DATA and verification["scene_parameters"]==COUNT,
          "Room verification receipt mismatch")
    meta = read(args.model/"public_checkpoint.json")
    check(meta["ply_sha256"]==PLY and sha(args.model/"point_cloud/iteration_30000/point_cloud.ply")==PLY,
          "Room PLY identity")
    check(meta["training_config"]==dict(eval=True,images="images_2",resolution=1,
          white_background=False,sh_degree=3) and sha(base.__file__)==TILED, "feature or camera version")
    args.output.mkdir(exist_ok=False)
    beat("qualifying private tree inference")
    library = compile_tree(work)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    parser = argparse.ArgumentParser()
    lp, pp = ModelParams(parser),PipelineParams(parser)
    fake = parser.parse_args(["-m",str(args.model),"--source_path",str(args.data),
                              "--images","images_2","-r","1","--eval"])
    ds, pipe = lp.extract(fake),pp.extract(fake)
    g = base.GaussianModel(3)
    scene = base.Scene(ds,g,load_iteration=30000,shuffle=False)
    train,held = scene.getTrainCameras(),scene.getTestCameras()
    src = [v.image_name for v in train]
    test = [v.image_name for v in held]
    names = sorted(src+test)
    check(len(src)==272 and len(test)==39 and len(set(names))==311 and test==names[::8]
          and src==[v for i,v in enumerate(names) if i%8]
          and meta["camera_names"][:39]==test and sorted(meta["camera_names"][39:])==src
          and [test[i] for i in CAL]==["DSCF4667","DSCF4683","DSCF4699","DSCF4715"],
          "camera split mismatch")
    check(all(cam.original_image.is_cuda and cam.image_height*cam.image_width==1616166
              for cam in train+held),"unexpected Room frame")
    check(g.get_xyz.shape==(N,3) and sum(x.numel() for x in tensors(g).values())==COUNT,
          "unexpected scene parameter count")
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    order = torch.cat([torch.randperm(272,generator=gen,device="cuda") for _ in range(4)])[:STEPS]
    order = order.cpu().tolist()
    cal = [torch.randperm(1616166,device="cuda",generator=torch.Generator(device="cuda")
            .manual_seed(20261214+i))[:40000].clone() for i in range(4)]
    teacher = None
    if args.arm=="teacher_ema":
        teacher = base.GaussianModel(3)
        teacher.active_sh_degree = 3
        for k,v in tensors(g).items():
            setattr(teacher,k,normalize(v,dim=1) if k=="_rotation" else v.clone())
    active = COUNT*(2 if teacher is not None else 1)
    check(active+1_000_000<=200_000_000,"active parameter cap")
    rates = [1.6e-6*float(scene.cameras_extent),.0025,.000125,.05,.005,.001]
    check(all(x>0 for x in rates),"bad learning rate")
    opt = None
    if args.arm!="untouched":
        opt = torch.optim.Adam([dict(name=k,lr=r,params=[getattr(g,k)]) for k,r in zip(KEYS,rates)],
                               lr=0.,eps=1e-15,betas=(.9,.999),fused=True)
    c = SimpleNamespace(arm=args.arm,out=args.output,dataset=ds,pipe=pipe,student=g,teacher=teacher,
                        opt=opt,ids=ids(g),train=train,held=held,order=order,n=N,step=0,
                        weights={},banks={},cal_indices=cal,proofs={},map_parity=None,
                        library=library,stop=stop,beat=beat,bg=torch.zeros(3,device="cuda"),
                        zero13=torch.zeros(13,device="cuda"),history=[],rows=[],refreshes=[],
                        start=then,initial=g._xyz.detach().clone(),grad=torch.zeros(N,device="cuda"),
                        weights_block=None,optimizer_error=None,train_sec=0.,last_probe=0)
    c.frozen_path = args.frozen_guidance
    c.frozen_hash = args.frozen_sha256
    c.weight_hashes = {}
    check((c.arm!="shuffled" and c.frozen_path is None and c.frozen_hash is None)
          or (c.arm=="shuffled" and c.frozen_path is not None and c.frozen_hash is not None),
          "shared weight pin applies to shuffled only")
    c.plan = dict(protocol="room-fixed-topology-v1",arm=c.arm,seed=SEED,train=src,held_out=test,
                  calibration=[test[i] for i in CAL],scored=[test[i] for i in range(39) if i not in CAL],
                  support_for_even=src[1::2],support_for_odd=src[::2],planned_camera_order=order,
                  cal_index_hashes=[hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest() for ix in cal],
                  learning_rates=dict(zip(KEYS,rates)),source_pin=os.environ["BOOKING_SOURCE_SHA256"],
                  job=os.environ["PBS_JOBID"],ply_sha256=PLY,dataset_sha256=DATA,tiled_sha256=TILED,
                  active_scene_parameters=active,head_parameter_reserve=1_000_000,
                  gaussian_id="original PLY vertex index",camera_extent=float(scene.cameras_extent),
                  torch=str(torch.__version__),cuda=torch.version.cuda,sklearn=sklearn.__version__,
                  gpu=torch.cuda.get_device_name(),new_optimizer=opt is not None,
                  lpips=dict(status="unavailable",reason="No prequalified LPIPS network and checkpoint in pinned runtime"))
    record(c.out/"inputs.json",c.plan)
    check_state(c)
    z = torch.tensor([2.,1.,2.,3.],device="cuda")
    check(torch.equal(percentile(z),torch.tensor([1.,.625,1.,1.375],device="cuda")),"midrank fixture")
    return c


@torch.no_grad()
def probe(c):
    """Fixed source probes only. Never used in the loss or for model selection."""
    check_state(c)
    g = c.student
    numerator = torch.zeros(N,device="cuda")
    support = torch.zeros_like(numerator)
    mean_errors = []
    for i in PROBES:
        beat(f"source diagnostic step {c.step} camera {i}")
        cam = c.train[i]
        pix = (base.render(cam,g,c.pipe,c.bg)["render"]-cam.original_image).abs().mean(0)
        e = base.backproject(cam,g,c.pipe,c.bg,map_to_bp=pix.contiguous())
        v = base.backproject(cam,g,c.pipe,c.bg)
        numerator += e["bp_scalars"][:,base.VisMapMode.SUM]
        support += v["bp_scalars"][:,base.VisMapMode.SUM]
        mean_errors.append(pix.mean())
    cov = g.get_covariance()
    check(cov.shape==(N,6),"covariance dimensions")
    delta = (g.get_xyz-c.initial).norm(dim=1)
    grads = c.grad / max(c.step-c.last_probe,1)
    seen = support>1e-8
    features = torch.cat((g.get_xyz,cov,g.get_opacity,delta[:,None],grads[:,None],
                          (numerator/support.clamp_min(1e-8)).masked_fill(~seen,0)[:,None],
                          support[:,None]),1).contiguous()
    check(features.shape==(N,14) and torch.isfinite(features).all() and seen.any(),"invalid history")
    path = c.out/f"history_{c.step:04d}.pt"
    labels = ["x","y","z","cov_xx","cov_xy","cov_xz","cov_yy","cov_yz","cov_zz",
              "opacity","displacement_norm","block_mean_xyz_grad_norm","supported_rgb_mae","support"]
    Writer(path,128*2**20).save(dict(step=c.step,columns=labels,source_indices=PROBES,
                                     features=features,valid_error="support > 1e-8"))
    item = dict(step=c.step,sha256=sha(path),file=path.name,means=features.mean(0).tolist(),
                columns=labels,source_probe_mae=float(torch.stack(mean_errors).mean()),
                supported_count=int(seen.sum()),mean_supported_error=float(features[seen,12].mean()))
    c.history.append(item)
    c.grad.zero_()
    c.last_probe = c.step
    record(c.out/"history.json",c.history)


@torch.no_grad()
def teacher_step(c):
    ratio = 1-2**(-1/250)
    for k,target in tensors(c.teacher).items():
        value = getattr(c.student,k)
        if k=="_rotation":
            current = normalize(value,dim=1)
            flip = (target*current).sum(dim=1,keepdim=True)<0
            target.lerp_(torch.where(flip,-current,current),ratio)
            target.copy_(normalize(target,dim=1))
        else:
            target.lerp_(value,ratio)


def reference_step(c):
    """One bounded check using the exact first rendered loss gradients."""
    refs = []
    for group in c.opt.param_groups:
        p = group["params"][0]
        signal = p.grad.flatten(1).abs().amax(1)
        ix = torch.topk(signal,1024).indices
        sample = torch.nn.Parameter(p.detach()[ix].clone())
        sample.grad = p.grad[ix].clone()
        refs.append((p,ix,sample,group["lr"]))
    # The update is elementwise. This does not take a second step on the scene.
    adam = torch.optim.Adam([dict(params=[v],lr=lr) for _,_,v,lr in refs],
                            lr=0.,eps=1e-15,betas=(.9,.999),foreach=False,fused=False)
    adam.step()
    return refs


def update(c, index):
    g = c.student
    cam = c.train[index]
    c.opt.zero_grad(set_to_none=True)
    rgb = base.render(cam,g,c.pipe,c.bg)["render"]
    gt = cam.original_image.detach()
    error = (rgb-gt).abs().mean(0)
    w = c.weights[index] if c.weights else None
    if c.arm!="plain":
        check(w is not None and not w.requires_grad,"missing detached treatment")
    weighted = (error*w).mean() if w is not None else error.mean()
    similarity = ssim(rgb,gt)
    loss = .8*weighted+.2*(1-similarity)
    check(torch.isfinite(loss),"nonfinite student loss")
    loss.backward()
    grads = [getattr(g,k).grad for k in KEYS]
    check(all(v is not None for v in grads),"missing parameter gradient")
    grad_norms = torch.stack([v.detach().norm() for v in grads])
    check(torch.isfinite(grad_norms).all() and grad_norms.sum()>0,"nonfinite or zero gradient")
    with torch.no_grad():
        c.grad.add_(g._xyz.grad.norm(dim=1))
    refs = reference_step(c) if c.step==0 else None
    c.opt.step()
    c.step += 1
    if refs is not None:
        maxima = {}
        for k,(p,ix,v,_) in zip(KEYS,refs):
            diff = (p.detach()[ix]-v.detach()).abs()
            maxima[k] = float(diff.max())
            check(torch.allclose(p.detach()[ix],v.detach(),rtol=2e-6,atol=2e-7),"Adam parity failure "+k)
        c.optimizer_error = maxima
        record(c.out/"adam_parity.json",maxima)
    if c.teacher is not None:
        teacher_step(c)
    values = torch.stack([loss.detach(),error.detach().mean(),weighted.detach(),similarity.detach(),
                          grad_norms.norm()]).tolist()
    c.rows.append(dict(step=c.step,camera=index,loss=values[0],rgb_mae=values[1],
                       weighted_l1=values[2],ssim=values[3],gradient_norm=values[4]))
    if c.step==1 or c.step%50==0:
        check_state(c)
    if c.step%25==0:
        beat(f"student update {c.step}/1000")
        record(c.out/"training_progress.json",c.rows)


def guidance_identity(plan):
    return {k:plan[k] for k in ("protocol","seed","train","held_out","calibration","scored",
        "support_for_even","support_for_odd","planned_camera_order","cal_index_hashes",
        "learning_rates","ply_sha256","dataset_sha256","tiled_sha256")}


@torch.no_grad()
def shuffled_from_fixed(c):
    path = c.frozen_path
    check(path.name=="fixed_guidance.pt" and path.is_file() and not path.is_symlink()
          and path.stat().st_size<2*GIB and (path.parent/"COMPLETE").is_file(),
          "a completed fixed control is required")
    files = read(path.parent/"artifacts.json")
    check(files[path.name]==c.frozen_hash==sha(path) and
          files["results.json"]==sha(path.parent/"results.json"), "fixed control digest differs")
    result = read(path.parent/"results.json")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    check(result["plan"]["arm"]=="fixed" and result["updates"]==1000
          and result["pre_permutation_sha256"]==bundle["hashes"]
          and bundle["identity"]==guidance_identity(c.plan)
          and set(bundle["weights"])==set(range(272)), "wrong paired control")
    out = {}
    for i,cam in enumerate(c.train):
        if i%16==0:
            beat(f"verified fixed map {i}/272")
        raw = bundle["weights"][i]
        check(raw.dtype==torch.float32 and tuple(raw.shape)==(cam.image_height,cam.image_width),
              "unexpected frozen weight shape")
        c.weight_hashes[str(i)] = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
        w = raw.cuda().flatten()
        check(w.min()>=.5 and w.max()<=1.5 and (w.mean()-1).abs()<2e-6,
              "frozen weight range differs")
        gen = torch.Generator(device="cuda").manual_seed(420000+i)
        out[i] = w[torch.randperm(len(w),device="cuda",generator=gen)].view_as(raw)
    check(c.weight_hashes==bundle["hashes"],"pre-permutation camera hashes differ")
    return out, {}


def optimize(c):
    probe(c)
    if c.arm=="untouched":
        return
    for b in range(4):
        beat(f"block {b} start")
        initial = c.arm in ("shuffled","fixed")
        if c.arm!="plain" and (not initial or b==0):
            ids_for_block = (list(range(272)) if initial else
                             sorted(set(c.order[b*BLOCK:(b+1)*BLOCK])))
            c.weights = {}
            c.weights_block = None
            c.opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            start = time.monotonic()
            weights, banks = (shuffled_from_fixed(c) if c.frozen_path is not None
                              else guidance(c,b,ids_for_block))
            c.weights, c.banks, c.weights_block = weights, banks, b
            del weights,banks
            torch.cuda.synchronize()
            c.refreshes.append(dict(step=c.step,cameras=ids_for_block,block=b,
                                    seconds=time.monotonic()-start,ema_folds=sorted(c.banks)))
            record(c.out/"refreshes.json",c.refreshes)
        start = time.monotonic()
        for i in c.order[b*BLOCK:(b+1)*BLOCK]:
            stop()
            update(c,i)
        torch.cuda.synchronize()
        c.train_sec += time.monotonic()-start
        check(c.step==(b+1)*BLOCK,"training dose drift")
        probe(c)
    check(c.step==1000 and [r["camera"] for r in c.rows]==c.order and c.optimizer_error is not None,
          "training schedule mismatch")
    check_state(c)
    check(float((c.initial-c.student._xyz).norm())>0,"scene positions did not change")


@torch.no_grad()
def evaluate(c):
    beat("fresh final student posthoc SH4")
    torch.cuda.synchronize()
    start = time.monotonic()
    bank = features(c,c.student,list(range(272)))
    tree = fit_head(c,c.student,bank,"posthoc")
    output = {}
    for i,cam in enumerate(c.held):
        if i in CAL:
            continue
        beat(f"final score {i} {cam.image_name}")
        start_gpu = torch.cuda.Event(enable_timing=True)
        end_gpu = torch.cuda.Event(enable_timing=True)
        start_gpu.record()
        rgb = base.render(cam,c.student,c.pipe,c.bg)["render"]
        gt = cam.original_image
        err = rgb-gt
        psnr = -10*torch.log10(err.square().mean(dtype=torch.float64))
        similarity = ssim(rgb,gt)
        pred = tree(maps(c,c.student,bank,cam))
        end_gpu.record()
        metrics = score(err.abs().mean(0).flatten(),pred)
        metrics.update(psnr=float(psnr),ssim=float(similarity),
                       rgb_features_and_head_ms=start_gpu.elapsed_time(end_gpu))
        output[cam.image_name] = metrics
    check(list(output)==c.plan["scored"] and len(output)==35,"incomplete test panel")
    return output,time.monotonic()-start


def interrupt_state(c):
    # The block transition is atomic. If weights_block is None, regenerate
    # the pending block from its last committed scene and evidence state.
    if c.arm=="untouched" or (c.out/"student.pt").exists():
        return
    check_state(c)
    # All float32 weights in [0.5,1.5] have the same high byte, 0x3f.
    # Preserve the remaining three bytes exactly. Retain only future lookups.
    check(sys.byteorder=="little","checkpoint byte order")
    future = set(c.order[c.step:] if c.arm in ("fixed","shuffled")
                 else c.order[c.step:((c.step+BLOCK-1)//BLOCK)*BLOCK])
    if c.weights_block is not None and c.step%BLOCK==0 and c.weights_block==c.step//BLOCK:
        future.update(c.order[c.step:c.step+BLOCK])
    packed = {}
    for key in future.intersection(c.weights):
        w = c.weights[key].contiguous().view(torch.uint8).view(-1,4)
        check((w[:,3]==63).all(),"weight encoding changed")
        packed[key] = w[:,:3].contiguous()
    checkpoint = dict(protocol=c.plan,step=c.step,student=tensors(c.student),
                      optimizer=c.opt.state_dict(),teacher=tensors(c.teacher) if c.teacher else None,
                      ema_banks=c.banks,weights_le24=packed,weight_msb=63,weights_block=c.weights_block,
                      gradients_since_probe=c.grad,last_probe=c.last_probe,
                      history=c.history,progress=c.rows,refreshes=c.refreshes,
                      rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                      first_update=c.optimizer_error,tree_parity=c.proofs,
                      weight_hashes=c.weight_hashes,frozen_guidance_sha256=c.frozen_hash,
                      initial_xyz=c.initial,calibration_indices=c.cal_indices,
                      complete=False)
    cap = 7*GIB if c.arm=="feature_ema" else int(2.57*GIB)
    path = c.out/"interrupted.pt"
    Writer(path,cap).save(checkpoint)
    record(c.out/"interrupted.json",dict(step=c.step,sha256=sha(path),bytes=path.stat().st_size))


def main(args):
    c = setup(args)
    try:
        optimize(c)
        stop()
        check_state(c)
        if c.arm!="untouched":
            student = c.out/"student.pt"
            Writer(student,512*2**20).save(dict(step=c.step,sh_degree=3,original_ply_sha256=PLY,
                                               row_count=N,parameters=tensors(c.student)))
            # Verify actual serialized weights before evaluating the saved student.
            saved = torch.load(student,map_location="cpu",weights_only=True)
            check(saved["step"]==1000 and saved["row_count"]==N
                  and all(torch.equal(saved["parameters"][k].cuda(),v)
                          for k,v in tensors(c.student).items()),"checkpoint roundtrip mismatch")
            del saved
        if c.arm in ("fixed","shuffled"):
            check(len(c.weight_hashes)==272,"missing pre-permutation maps")
        if c.arm=="fixed":
            # Never coexist with a full interruption checkpoint. The student is
            # already complete, and this read-only artifact serves the paired arm.
            frozen = c.out/"fixed_guidance.pt"
            Writer(frozen,2*GIB).save(dict(identity=guidance_identity(c.plan),
                                            hashes=c.weight_hashes,weights=c.weights))
            c.frozen_hash = sha(frozen)
        c.teacher,c.opt,c.banks,c.weights = None,None,{},{}
        for k in KEYS:
            getattr(c.student,k).grad = None
        torch.cuda.empty_cache()
        out,elapsed = evaluate(c)
        averages = {}
        for metric in ("psnr","ssim","ause_common_mask","pearson","mean_rgb_abs_error"):
            entries = [v[metric] for v in out.values()]
            averages[metric] = None if None in entries else sum(entries)/len(entries)
        result = dict(plan=c.plan,updates=c.step,per_camera=out,means=averages,history=c.history,
                      refreshes=c.refreshes,adam_max_abs=c.optimizer_error,tree_parity=c.proofs,
                      pre_permutation_sha256=c.weight_hashes,frozen_guidance_sha256=c.frozen_hash,
                      fixed_shuffled_status=("UNQUALIFIED_UNTIL_EXACT_PAIR_CHECK"
                                             if c.arm in ("fixed","shuffled") else "not_applicable"),
                      scalar_map_max_abs=c.map_parity,training_seconds=c.train_sec,
                      posthoc_seconds=elapsed,elapsed_sec=time.monotonic()-c.start,
                      peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved())
        record(c.out/"results.json",result)
        hashes = {}
        for item in sorted(c.out.iterdir()):
            beat("hash "+item.name)
            check(item.is_file(),"unexpected output entry")
            hashes[item.name] = sha(item)
        record(c.out/"artifacts.json",hashes)
        stop()
        (c.out/"COMPLETE").write_text("complete\n")
        pulse("Room refinement complete")
    except InterruptedError:
        interrupt_state(c)
        raise


if __name__=="__main__":
    signal.signal(signal.SIGTERM,terminate)
    signal.signal(signal.SIGINT,terminate)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--frozen-guidance",type=Path)
    p.add_argument("--frozen-sha256")
    main(p.parse_args())
