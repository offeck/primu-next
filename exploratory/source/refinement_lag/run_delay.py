"""Room follow-up arm. Consume the preceding block's raw or EMA primitive statistics."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"refinement"
# Permit only the reviewed text, with CRLF or LF packaging.
PINS = {
    "run.py": "0f648aaa5457d59a0358473b6fe423845ab44eb4ec51c972b184265e5533f911",
    "evidence.py": "ab2de73b961a8e8d44d6e7856dff52f75cb6a2497d98f2ae8ae24cc438299d7b",
    "hgb.cu": "9e796837d4a53865c4a4695857e63930b5c46baf7bb929066fb0082da30ad0c2",
}
for filename, expected in PINS.items():
    text = (BASE/filename).read_bytes().replace(b"\r\n",b"\n")
    if hashlib.sha256(text).hexdigest() != expected:
        raise RuntimeError("unreviewed fixed-topology dependency: "+filename)
sys.path.insert(0,str(BASE))
spec = importlib.util.spec_from_file_location("fixed_topology_reference",BASE/"run.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
from evidence import check

ARMS = ("feature_delay", "feature_delay_ema")
LAG_STEPS = [0,0,250,500]
FIELDS = ("error","visibility","fov_counter")


def digest(value):
    return isinstance(value,str) and re.fullmatch("[a-f0-9]{64}",value) is not None


def identity_sha(plan):
    data = json.dumps(core.guidance_identity(plan), sort_keys=True, separators=(",",":"),
                      allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def verified_proof(path,pin):
    # A distinct reviewer checks the referenced numerical evidence. Only a
    # compact, hash-bound disposition enters this run. No metric is accepted.
    check(digest(pin) and path.is_file() and not path.is_symlink() and
          0 < path.stat().st_size <= 64*1024, "missing bounded proof")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==pin,"fixed-topology proof digest mismatch")
    proof = json.loads(raw)
    check(set(proof)=={"protocol","reviewer","review_sha256","identity_sha256","job_id",
                      "source_sha256","arm","checks","status"}
          and proof["protocol"]=="primu-fixed-topology-numerical-proof-v1"
          and proof["status"]=="INDEPENDENT_NUMERICAL_CHECKS_PASSED"
          and isinstance(proof["reviewer"],str) and proof["reviewer"].strip()
          and proof["reviewer"].strip()!="review_existing"
          and proof["arm"] in {"fixed","refreshed","feature_ema","teacher_ema"}
          and re.fullmatch(r"[0-9]+\.[A-Za-z0-9.-]+",proof["job_id"])
          and proof["job_id"]!=os.environ["PBS_JOBID"]
          and all(digest(proof[k]) for k in ("review_sha256","source_sha256","identity_sha256")),
          "independent numerical signoff for an original guided arm required")
    wanted = {"source_and_binding","fixed_topology","finite_student_and_adam",
              "adam_reference_parity","crossfit_support","scalar_map_parity",
              "cpu_cuda_hgb_parity","bounded_detached_weights"}
    check(set(proof["checks"])==wanted and all(v is True for v in proof["checks"].values()),
          "fixed-topology numerical gate incomplete")
    return proof


def bank_sha(bank):
    # Provenance only. No estimator sees hashes. Copy at most 18.75 MiB per chunk.
    check(set(bank)==set(FIELDS),"unexpected feature fields")
    h = hashlib.sha256()
    for name in FIELDS:
        t = bank[name]
        check(t.is_cuda and t.dtype==torch.float32 and not t.requires_grad,"wrong bank type")
        h.update(name.encode())
        for part in t.split(32768):
            core.stop()
            h.update(memoryview(part.contiguous().cpu().numpy()).cast("B"))
    return h.hexdigest()


@torch.no_grad()
def refresh(c,b,query_indices):
    check(c.step==b*core.BLOCK and c.teacher is None and c.arm in ARMS,"wrong block state")
    if b:
        check(set(c.banks)=={0,1} and len(c.refreshes)==b and
              c.refreshes[-1]["step"]==LAG_STEPS[b],"cannot establish preceding bank")
    else:
        check(not c.banks and not c.refreshes,"seed bank must be fresh")
    pending, weights, rows = {},{},{}
    for fold in (0,1):
        ids = [i for i in query_indices if i%2==fold]
        support = [i for i in range(len(c.train)) if i%2!=fold]
        check(len(support)==136 and not set(ids).intersection(support),"cross-fit leakage")
        tag = f"block{b}_fold{fold}"
        core.beat("PREPARE NEXT "+c.arm+" "+tag)
        # At b=0 both arms use F0. At b>0 dispatch only the previous bank.
        # Cache Fb or Eb = lerp(Fb, E[b-1], 0.5) for the next block. This
        # consumes [F0, E0, E1, E2], exactly EMA of [F0, F0, F1, F2].
        old = c.banks.get(fold) if c.arm=="feature_delay_ema" else None
        current = core.features(c,c.student,support,old)
        pending[fold] = current
        used = current if b==0 else c.banks[fold]
        if b:
            check(all(used[k].data_ptr()!=current[k].data_ptr() for k in FIELDS),
                  "current evidence aliases delayed evidence")
        # Dispatch only the delayed bank. Camera projection, calibration residuals
        # and both HGB fits remain current, exactly as for refreshed guidance.
        tree = core.fit_head(c,c.student,used,tag)
        for j,i in enumerate(ids):
            if j%4==0:
                core.beat(f"DELAYED weights {tag} {j}/{len(ids)}")
            cam = c.train[i]
            w = core.percentile(tree(core.maps(c,c.student,used,cam)))
            weights[i] = w.view(cam.image_height,cam.image_width)
        del tree
        torch.cuda.synchronize()
        then = time.monotonic()
        current_pin = bank_sha(current)
        used_pin = current_pin if b==0 else bank_sha(used)
        if b:
            check(used_pin==c.refreshes[-1]["banks"][str(fold)]["current_sha256"],
                  "previous bank changed before/during use")
        rows[str(fold)] = dict(current_step=c.step,used_step=LAG_STEPS[b],
            current_sha256=current_pin,used_sha256=used_pin,hash_seconds=time.monotonic()-then,
            support=support,queries=ids)
    check(set(weights)==set(query_indices) and set(pending)=={0,1},"partial refresh")
    return weights,pending,rows


def train(c):
    core.probe(c)
    for b in range(4):
        core.beat(f"DELAY block {b}")
        core.check_state(c)
        ids = c.order[b*core.BLOCK:(b+1)*core.BLOCK]
        queries = sorted(set(ids))
        c.weights,c.weights_block = {},None
        c.opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        start = time.monotonic()
        # Commit after both folds. A STOP during refresh keeps the last banks.
        weights,banks,rows = refresh(c,b,queries)
        c.weights,c.banks,c.weights_block = weights,banks,b
        del weights,banks
        torch.cuda.synchronize()
        c.refreshes.append(dict(step=c.step,block=b,cameras=queries,banks=rows,
            seconds=time.monotonic()-start,ema_folds=([0,1] if b and c.arm=="feature_delay_ema" else []),
            used_evidence_step=LAG_STEPS[b]))
        core.record(c.out/"refreshes.json",c.refreshes)
        start = time.monotonic()
        for i in ids:
            core.stop()
            core.update(c,i)
        torch.cuda.synchronize()
        c.train_sec += time.monotonic()-start
        check(c.step==(b+1)*core.BLOCK,"dose mismatch")
        core.probe(c)
    check(c.step==1000 and [r["camera"] for r in c.rows]==c.order and
          c.optimizer_error is not None and [r["step"] for r in c.history]==[0,250,500,750,1000]
          and [r["used_evidence_step"] for r in c.refreshes]==LAG_STEPS,"incomplete delay protocol")
    core.check_state(c)
    check(float((c.initial-c.student._xyz).norm())>0,"scene positions did not change")


def save_interruption(c):
    if (c.out/"student.pt").exists():
        return
    core.check_state(c)
    # The largest state holds two full banks and at most 250 FP32 weight maps.
    # No extra scene copy or teacher is retained.
    check(len(c.weights)<=core.BLOCK and len(c.banks)<=2,"unexpected delayed state size")
    payload = dict(protocol=c.plan,complete=False,step=c.step,student=core.tensors(c.student),
        optimizer=c.opt.state_dict(),delay_banks=c.banks,weights=c.weights,
        weights_block=c.weights_block,gradients_since_probe=c.grad,last_probe=c.last_probe,
        history=c.history,progress=c.rows,refreshes=c.refreshes,rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(),first_update=c.optimizer_error,tree_parity=c.proofs,
        initial_xyz=c.initial,calibration_indices=c.cal_indices)
    path = c.out/"interrupted.pt"
    core.Writer(path,7*core.GIB).save(payload)
    core.record(c.out/"interrupted.json",dict(step=c.step,sha256=core.sha(path),
                                            bytes=path.stat().st_size))


def finalize(c):
    model_path = c.out/"student.pt"
    tensors = core.tensors(c.student)
    core.Writer(model_path,512*2**20).save(dict(step=c.step,sh_degree=3,
        original_ply_sha256=core.PLY,row_count=core.N,parameters=tensors))
    saved = torch.load(model_path,map_location="cpu",weights_only=True)
    check(saved["step"]==1000 and saved["row_count"]==core.N and
          all(torch.equal(saved["parameters"][k].cuda(),v) for k,v in tensors.items()),
          "student checkpoint differs")
    del saved
    c.opt,c.banks,c.weights = None,{},{}
    for k in core.KEYS:
        getattr(c.student,k).grad = None
    torch.cuda.empty_cache()
    per_camera,elapsed = core.evaluate(c)
    averages = {}
    for key in ("psnr","ssim","ause_common_mask","pearson","mean_rgb_abs_error"):
        values = [r[key] for r in per_camera.values()]
        averages[key] = None if None in values else sum(values)/len(values)
    result = dict(plan=c.plan,updates=c.step,per_camera=per_camera,means=averages,history=c.history,
        refreshes=c.refreshes,adam_max_abs=c.optimizer_error,tree_parity=c.proofs,
        scalar_map_max_abs=c.map_parity,training_seconds=c.train_sec,posthoc_seconds=elapsed,
        elapsed_sec=time.monotonic()-c.start,peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        provenance_hash_seconds=sum(v["hash_seconds"] for r in c.refreshes for v in r["banks"].values()))
    core.record(c.out/"results.json",result)
    files = {}
    for p in sorted(c.out.iterdir()):
        core.beat("hash "+p.name)
        check(p.is_file() and not p.is_symlink(),"unexpected delayed output")
        files[p.name] = core.sha(p)
    required = {"student.pt","posthoc.pkl","results.json","inputs.json","adam_parity.json",
                "refreshes.json","history.json","training_progress.json","proof.json"}
    required.update(h["file"] for h in c.history)
    check(set(files)==required and files["proof.json"]==c.plan["proof_sha256"],
          "delayed result membership differs")
    core.record(c.out/"artifacts.json",files)
    core.stop()
    (c.out/"COMPLETE").write_text("complete\n")
    core.pulse("delayed-feature arm complete")


def main(args):
    signal.signal(signal.SIGTERM,core.terminate)
    signal.signal(signal.SIGINT,core.terminate)
    core.stop()
    check(args.output.resolve()==core.STAGE.resolve()/"refinement_results"
          and os.environ.get("PRIMU_ARM")==args.arm and os.environ.get("PBS_JOBID")
          and core.sha(core.STAGE/"source.sha256")==os.environ["BOOKING_SOURCE_SHA256"],
          "scheduled delayed arm with its own source required")
    proof = verified_proof(args.proof,args.proof_sha256)
    args.frozen_guidance,args.frozen_sha256 = None,None
    c = core.setup(args)
    check(identity_sha(c.plan)==proof["identity_sha256"] and c.teacher is None
          and c.opt is not None, "control schedule or dataset identity changed")
    (c.out/"proof.json").write_bytes(args.proof.read_bytes())
    check(core.sha(c.out/"proof.json")==args.proof_sha256,"prior review changed")
    c.plan.update(extension="feature-delay-v1",evidence_steps=LAG_STEPS,
        proof_sha256=args.proof_sha256,review_sha256=proof["review_sha256"],base_lf_sha256=PINS,
        identity_sha256=proof["identity_sha256"],driver_sha256=core.sha(__file__),
        warmup="initial current evidence for block 0", mixing=(.5 if args.arm=="feature_delay_ema" else 0.),
        head="fresh current student calibration and projections")
    core.record(c.out/"inputs.json",c.plan)
    try:
        train(c)
        core.stop()
        finalize(c)
    except InterruptedError:
        save_interruption(c)
        raise


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--arm",choices=ARMS,required=True)
    parser.add_argument("--proof",type=Path,required=True)
    parser.add_argument("--proof-sha256",required=True)
    main(parser.parse_args())
