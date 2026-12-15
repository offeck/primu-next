"""Matched PRIMU predictor and calibration-view experiments; scheduled CUDA only.

No target RGB is an input feature. All arms share center labels, feature
normalization and scoring pixels. Neighborhoods contain feature values only.
"""
from __future__ import annotations
import argparse, copy, hashlib, io, json, os, pickle, random, signal, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_CONV_BACKEND = {
    'deterministic': torch.backends.cudnn.deterministic,
    'benchmark': torch.backends.cudnn.benchmark,
    'cudnn_tf32': torch.backends.cudnn.allow_tf32,
    'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
}

def configure_convolution(settings=None):
    cfg = settings or {'deterministic': True, 'benchmark': False,
                       'cudnn_tf32': False, 'matmul_tf32': False}
    torch.backends.cudnn.deterministic = cfg['deterministic']
    torch.backends.cudnn.benchmark = cfg['benchmark']
    torch.backends.cudnn.allow_tf32 = cfg['cudnn_tf32']
    torch.backends.cuda.matmul.allow_tf32 = cfg['matmul_tf32']

configure_convolution()

MODES = ('MAX', 'MAXnoAlpha', 'SUM', 'SUMnoAlpha', 'MEAN', 'MEANnoAlpha')
BASE = [f'visibility_map_{x}_sh4' for x in MODES] + ['visibility_counter'] + [f'error_bp_map_{x}_sh4' for x in MODES]
THREE = [6, 4, 11]  # FoV, coverage MEAN, source RGB residual MEAN.
SIX = [6, 0, 4, 5, 10, 11]  # New declared subset, not a paper subset replication.
CONTEXT = [f'ablation_{f}_{i}' for f in ('valid', 'angle', 'visibility') for i in range(1, 9)]
SLOTS = [f'ablation_slot8_{i}' for i in range(1, 9)]
CAL16 = tuple(range(0, 32, 2))
N_LABELS = 160000
SEEDS = (42, 43, 44)
RADIUS = 8  # Four 5x5 valid convolutions; 3x3 uses central 9x9.
STEPS = 4096
BATCH = 256
STOP = False
ACTIVE = None

def check_stop():
    if STOP or (Path(os.environ.get('STAGE', '.'))/'STOP').exists():
        raise InterruptedError('stop requested; no complete result is published')

def beat(s):
    check_stop()
    print(s, flush=True)
    if os.environ.get('PRIMU_HEARTBEAT'):
        p = Path(os.environ['PRIMU_HEARTBEAT'])
        t = p.with_name(p.name + '.tmp')
        t.write_text(s + '\n')
        t.replace(p)

def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)

def request_stop(signum, frame):
    global STOP
    STOP = True

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()

def load_map(path, columns):
    # Labels and inputs are explicitly separate; no normalization from targets.
    if any(c.startswith(('gt_', 'pred_')) for c in columns):
        raise ValueError('rendered/ground truth target cannot be an input')
    with np.load(path, allow_pickle=False) as d:
        xs = torch.stack([torch.as_tensor(d[c], device='cuda', dtype=torch.float32) for c in columns])
        gt = torch.as_tensor(d['gt_rgb'], device='cuda', dtype=torch.float32)
        pred = torch.as_tensor(d['pred_rgb'], device='cuda', dtype=torch.float32)
        yy = (pred-gt).abs().mean(0)
    if xs.ndim != 3 or tuple(yy.shape) != tuple(xs.shape[1:]) or not torch.isfinite(xs).all() or not torch.isfinite(yy).all():
        raise ValueError('invalid input/label maps')
    return xs, yy


def manifest(model):
    folder = Path(model) / 'PRIMU/feature_maps_kappa8.00_sh4'
    m = json.loads((folder / 'split_manifest.json').read_text())
    paths = sorted((folder / 'test').glob('*_kappa8.00_SH4.npz'))
    views = m['held_out']
    if len(paths) != len(views) or [int(p.name[:5]) for p in paths] != list(range(len(views))):
        raise ValueError('feature order/count differs')
    if len(set(views)) != len(views) or set(views) & set(m['train']):
        raise ValueError('overlapping/duplicate source and held-out cameras')
    return m, paths

@torch.no_grad()
def metrics(y, pred):
    y = torch.as_tensor(y, device='cuda', dtype=torch.float64).flatten()
    p = torch.as_tensor(pred, device='cuda', dtype=torch.float64).flatten()
    if len(y) != len(p) or not torch.isfinite(y).all() or not torch.isfinite(p).all():
        raise ValueError('invalid scoring values')
    mu = y.mean()
    if mu <= 0:
        raise ValueError('zero error scoring image')
    oracle = y.sort(stable=True).values
    order = p.argsort(stable=True)
    removed = torch.linspace(0, .999, 100, device='cuda', dtype=torch.float64)[:-1]
    n = ((1 - removed) * len(y)).long().clamp_min(1)
    oc = oracle.cumsum(0)[n - 1] / n / mu
    pc = y[order].cumsum(0)[n - 1] / n / mu
    cor = torch.corrcoef(torch.stack((y, p)))[0, 1]
    # Quantile bins are descriptive on the frozen score image, never fit inputs.
    bins = []
    for a, b in zip(torch.linspace(0, len(y), 11).long()[:-1], torch.linspace(0, len(y), 11).long()[1:]):
        ids = order[int(a):int(b)]
        if not len(ids):
            continue
        bins.append({'count': len(ids), 'prediction': float(p[ids].mean()), 'error': float(y[ids].mean())})
    return {'ause_common_mask': float(torch.trapezoid(pc - oc, removed)),
            'pearson': float(cor) if torch.isfinite(cor) else None,
            'mae': float((p-y).abs().mean()), 'rmse': float((p-y).square().mean().sqrt()),
            'negative_prediction_fraction': float((p < 0).double().mean()),
            'pixels': len(y), 'mean_rgb_abs_error': float(mu),
            'removed_fraction': removed.cpu().tolist(), 'oracle_curve': oc.cpu().tolist(),
            'predicted_curve': pc.cpu().tolist(), 'calibration_bins': bins}

def build_bank(items, n_total, columns, radius=RADIUS):
    """One unique center set for every arm; sampling independent of label values.

    Prefixes within a camera are nested as image dose grows. Fixed total label
    count measures diversity, not the effect of more labeled pixels.
    """
    per, rem = divmod(n_total, len(items))
    bank = torch.empty((n_total, len(columns), 2*radius+1, 2*radius+1), device='cuda', dtype=torch.float32)
    labels = torch.empty(n_total, device='cuda', dtype=torch.float32)
    indices = []
    offset = 0
    rel = torch.arange(-radius, radius+1, device='cuda')
    for j, (scene, view_id, path) in enumerate(items):
        beat(f'BANK {scene} camera {view_id} {j+1}/{len(items)}')
        x, y = load_map(path, columns)
        h, w = y.shape
        count = per + (j < rem)
        if count > h*w:
            raise ValueError('unique center budget exceeds image')
        stable_seed = int(hashlib.sha256(f'primu-campaign-centers-v1/{scene}/{view_id}'.encode()).hexdigest()[:15], 16)
        g = torch.Generator(device='cuda').manual_seed(stable_seed)
        ix = torch.randperm(h*w, generator=g, device='cuda')[:count]
        labels[offset:offset+count] = y.flatten()[ix]
        for start in range(0, count, 2048):
            ii = ix[start:start+2048]
            yy = (ii[:, None] // w + rel[None]).clamp(0, h-1)
            xx = (ii[:, None] % w + rel[None]).clamp(0, w-1)
            patch = x[:, yy[:, :, None], xx[:, None, :]].permute(1, 0, 2, 3)
            if not torch.isfinite(patch).all():
                raise ValueError('nonfinite patch bank')
            bank[offset+start:offset+start+len(ii)] = patch
        indices.append({'scene': scene, 'camera': view_id, 'samples': count,
                        'index_sha256': hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest(),
                        'map_sha256': sha(path), 'shape': [h, w]})
        offset += count
        del x, y
    assert offset == n_total
    center = bank[:, :, radius, radius].float()
    mu, sd = center.mean(0), center.std(0).clamp_min(1e-6)
    ym, ys = labels.mean(), labels.std().clamp_min(1e-6)
    return bank, labels, mu, sd, ym, ys, indices

class ConvHead(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.kernel = kernel
        self.radius = 2*(kernel-1)
        self.net = nn.Sequential(nn.Conv2d(channels, 32, kernel), nn.SiLU(),
                                 nn.Conv2d(32, 32, kernel), nn.SiLU(),
                                 nn.Conv2d(32, 16, kernel), nn.SiLU(),
                                 nn.Conv2d(16, 1, kernel))
    def forward(self, x):
        return self.net(x.contiguous())

def checkpoint(path, model, opt, info, complete):
    payload = {'model': model.state_dict(), 'optimizer': opt.state_dict(),
               'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
               'info': info, 'complete': complete}
    tmp = Path(str(path)+'.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)

def fit_neural(bank, y, mu, sd, ym, ys, chosen, kernel, seed, dest, tag, steps=STEPS):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = ConvHead(len(chosen), kernel).double().cuda()
    count = sum(p.numel() for p in net.parameters())
    if count > 1000000:
        raise ValueError('uncertainty head parameter cap')
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator(device='cuda').manual_seed(seed+1000)
    target = ((y-ym)/ys).double()
    radius = net.radius
    center = bank.shape[-1]//2
    if radius > center:
        raise ValueError('patch bank lacks receptive field halo')
    t0 = time.monotonic()
    losses = []
    channel_index = torch.tensor(chosen, device='cuda', dtype=torch.long)
    info = {'tag': tag, 'seed': seed, 'kernel': kernel, 'channels': chosen, 'parameters': count,
            'mu': mu.cpu(), 'sd': sd.cpu(), 'label_mean': ym.cpu(), 'label_std': ys.cpu(),
            'batch': BATCH, 'steps_planned': steps, 'index_generator_state': None,
            'neural_dtype': 'float64', 'stored_features_and_normalization_dtype': 'float32',
            'precision_revision': 'r3'}
    try:
        for step in range(steps):
            check_stop()
            ids = torch.randint(len(y), (BATCH,), device='cuda', generator=rng)
            xx = bank[ids[:,None], channel_index[None,:], center-radius:center+radius+1, center-radius:center+radius+1].float()
            xx = ((xx-mu[chosen][None, :, None, None])/sd[chosen][None, :, None, None]).clamp(-12, 12)
            optimizer.zero_grad(set_to_none=True)
            out = net(xx.double()).flatten()
            loss = F.mse_loss(out, target[ids])
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            info['steps_completed'] = step+1
            if (step+1) % 128 == 0:
                losses.append(float(loss.detach()))
                beat(f'FIT {tag} seed {seed} step {step+1}/{steps}')
    except BaseException:
        info['index_generator_state'] = rng.get_state()
        checkpoint(dest/(tag+'.interrupted.pt'), net, optimizer, info, False)
        raise
    torch.cuda.synchronize()
    info['index_generator_state'] = rng.get_state()
    checkpoint(dest/(tag+'.pt'), net, optimizer, info, True)
    return net.eval(), {'parameters': count, 'fit_seconds': time.monotonic()-t0,
                       'steps': steps, 'batch': BATCH, 'last_training_losses': losses[-8:],
                       'neural_dtype': 'float64', 'precision_revision': 'r3'}

@torch.no_grad()
def infer_normalized(net, x, strip_rows=96):
    """FP32-normalized maps become FP64 only at the neural boundary."""
    if next(net.parameters()).dtype != torch.float64:
        raise ValueError('R3 requires FP64 neural parameters')
    if strip_rows <= 0:
        raise ValueError('invalid strip height')
    x = x.double()
    h, w = x.shape[1:]
    r = net.radius
    padded = F.pad(x[None], (r, r, r, r), mode='replicate') if r else x[None]
    pred = torch.empty((h, w), device='cuda', dtype=torch.float64)
    for lo in range(0, h, strip_rows):
        check_stop()
        hi = min(h, lo+strip_rows)
        pred[lo:hi] = net(padded[:, :, lo:hi+2*r])[0, 0]
    return pred

@torch.no_grad()
def infer_net(net, x_maps, chosen, mu, sd, ym, ys):
    # Normalize and clamp at the same FP32 precision as the stored fit centers.
    x = x_maps[chosen]
    x = ((x-mu[chosen, None, None])/sd[chosen, None, None]).clamp(-12, 12)
    return infer_normalized(net, x)*ys.double()+ym.double()

def explicit_convolution_reference(net, x):
    """Independent unfold plus matrix product in CUDA FP64, without Conv2d."""
    if x.dtype != torch.float64:
        raise ValueError('reference precision')
    for layer in net.net:
        if isinstance(layer, nn.Conv2d):
            kh, kw = layer.kernel_size
            n, _, h, w = x.shape
            if layer.stride != (1,1) or layer.padding != (0,0) or layer.groups != 1:
                raise ValueError('unsupported qualification layer')
            windows = F.unfold(x, (kh,kw))
            x = torch.matmul(layer.weight.reshape(layer.out_channels,-1)[None],windows)
            x = x + layer.bias[None,:,None]
            x = x.reshape(n,layer.out_channels,h-kh+1,w-kw+1)
        elif isinstance(layer, nn.SiLU):
            x = F.silu(x)
        else:
            raise ValueError('unexpected qualification layer')
    return x

@torch.no_grad()
def structural_gpu_checks():
    if not torch.cuda.is_available():
        raise RuntimeError('scheduled CUDA required')
    torch.manual_seed(7)
    configure_convolution()
    started=time.monotonic()
    report = {'complete': False, 'source_sha256': sha(Path(__file__)),
              'torch': str(torch.__version__), 'cuda': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(), 'cudnn': torch.backends.cudnn.version(),
              'neural_dtype': 'float64', 'storage_normalization_dtype': 'float32',
              'precision_revision': 'r3', 'legacy_default_backend': DEFAULT_CONV_BACKEND,
              'candidate_backend': {'deterministic': True, 'benchmark': False,
                                    'cudnn_tf32': False, 'matmul_tf32': False},
              'original_fp32_atol': 2e-6, 'original_fp32_rtol': 2e-5,
              'candidate_atol': 1e-10, 'candidate_rtol': 1e-9,
              'expected_cases': 108, 'cases': [], 'optimizer_checks': []}
    receipt=Path(os.environ['STAGE'])/'predictor_gpu_qualification.json'
    failures=[]
    try:
        for height in (35,101):
            for channels in (3,13,45):
                x32=torch.randn(1,channels,height,37,device='cuda',dtype=torch.float32)
                probes=[(0,0),(0,36),(height-1,0),(height-1,36),(height//2,19)]
                if height==101: probes += [(95,19),(96,19)]
                for kernel in (1,3,5):
                    check_stop()
                    legacy_net=ConvHead(channels,kernel).cuda().eval()
                    net=copy.deepcopy(legacy_net).double()
                    r=net.radius
                    padded32=F.pad(x32,(r,r,r,r),mode='replicate') if r else x32
                    configure_convolution(DEFAULT_CONV_BACKEND)
                    legacy_full=legacy_net.net(padded32)[0,0]
                    legacy_patch=[legacy_net.net(padded32[:,:,yy:yy+2*r+1,xx:xx+2*r+1]).flatten()[0] for yy,xx in probes]
                    configure_convolution()
                    padded=padded32.double()
                    full=net(padded)[0,0]
                    reference=explicit_convolution_reference(net,padded)[0,0]
                    strips=infer_normalized(net,x32[0],96)
                    for n,(yy,xx) in enumerate(probes):
                        patch=padded[:,:,yy:yy+2*r+1,xx:xx+2*r+1].contiguous()
                        one=net(patch).flatten()[0]
                        batch=net(patch.expand(BATCH,-1,-1,-1).contiguous()).flatten()
                        manual=explicit_convolution_reference(net,patch).flatten()[0]
                        comparisons={
                            'patch_full':torch.allclose(one,full[yy,xx],atol=1e-10,rtol=1e-9),
                            'batch_patch':torch.allclose(batch,one.expand_as(batch),atol=1e-10,rtol=1e-9),
                            'patch_reference':torch.allclose(one,manual,atol=1e-10,rtol=1e-9),
                            'full_reference':torch.allclose(full[yy,xx],reference[yy,xx],atol=1e-10,rtol=1e-9),
                            'strip_full':torch.allclose(strips[yy,xx],full[yy,xx],atol=1e-10,rtol=1e-9)}
                        row={'height':height,'width':37,'channels':channels,'kernel':kernel,'y':yy,'x':xx,
                             'legacy_fp32_patch':float(legacy_patch[n]),'legacy_fp32_full':float(legacy_full[yy,xx]),
                             'legacy_fp32_pass':bool(torch.allclose(legacy_patch[n],legacy_full[yy,xx],atol=2e-6,rtol=2e-5)),
                             'candidate_patch':float(one),'candidate_full':float(full[yy,xx]),
                             'candidate_strip':float(strips[yy,xx]),'candidate_batch_min':float(batch.min()),
                             'candidate_batch_max':float(batch.max()),'explicit_patch':float(manual),
                             'explicit_full':float(reference[yy,xx]),'checks':{k:bool(v) for k,v in comparisons.items()},
                             'candidate_pass':all(bool(v) for v in comparisons.values())}
                        report['cases'].append(row)
                        if not row['candidate_pass']: failures.append(len(report['cases']))
                    atomic_json(receipt,report)
                    beat(f'R3 PARITY height {height} channels {channels} kernel {kernel}; {len(report["cases"])} cases')
                    del net,legacy_net,full,reference,strips,legacy_full,legacy_patch,batch,patch,padded,padded32
        # All candidate cases are recorded even if a numerical comparison fails.
        if len(report['cases']) != 108 or failures:
            raise ValueError('R3 forward qualification failed cases '+str(failures))
        for kernel in (1,3,5):
            with torch.enable_grad():
                torch.manual_seed(100+kernel)
                net=ConvHead(13,kernel).double().cuda()
                ref=copy.deepcopy(net)
                r=net.radius
                inputs=torch.randn(8,13,2*r+1,2*r+1,device='cuda',dtype=torch.float32).double()
                target=torch.randn(8,device='cuda',dtype=torch.float32).double()
                direct=net(inputs).flatten()
                manual=explicit_convolution_reference(ref,inputs).flatten()
                loss=F.mse_loss(direct,target)
                reference_loss=F.mse_loss(manual,target)
                gradients=torch.autograd.grad(loss,tuple(net.parameters()))
                reference_gradients=torch.autograd.grad(reference_loss,tuple(ref.parameters()))
                gradient_ok=all(torch.allclose(g,r,atol=1e-10,rtol=1e-9) for g,r in zip(gradients,reference_gradients))
                max_gradient_gap=max(float((g-r).abs().max()) for g,r in zip(gradients,reference_gradients))
                optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
                before=[p.detach().clone() for p in net.parameters()]
                for p,g in zip(net.parameters(),gradients): p.grad=g
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
                finite=all(bool(torch.isfinite(p).all()) for p in net.parameters())
                changed=any(not torch.equal(p,b) for p,b in zip(net.parameters(),before))
                moments64=all(v['exp_avg'].dtype==v['exp_avg_sq'].dtype==torch.float64 for v in optimizer.state.values())
                payload=io.BytesIO()
                torch.save({'model':net.state_dict(),'optimizer':optimizer.state_dict()},payload)
                checkpoint_digest=hashlib.sha256(payload.getvalue()).hexdigest()
                payload.seek(0)
                saved=torch.load(payload,weights_only=False)
                restored=ConvHead(13,kernel).double().cuda()
                restored.load_state_dict(saved['model'])
                restored_optimizer=torch.optim.AdamW(restored.parameters(),lr=.001,weight_decay=.0001)
                restored_optimizer.load_state_dict(saved['optimizer'])
                state_equal=all(torch.equal(p,q) for p,q in zip(net.parameters(),restored.parameters()))
                optimizer_equal=all(torch.equal(v[k],restored_optimizer.state[q][k]) for (p,v),q in zip(optimizer.state.items(),restored.parameters()) for k in ('exp_avg','exp_avg_sq','step'))
                output_equal=torch.equal(net(inputs),restored(inputs))
                row={'kernel':kernel,'parameters':sum(p.numel() for p in net.parameters()),
                     'loss':float(loss.detach()),'reference_loss':float(reference_loss.detach()),
                     'gradient_parity':bool(gradient_ok),'max_gradient_abs_difference':max_gradient_gap,
                     'finite_after_step':finite,'parameters_changed':changed,'moments_float64':moments64,
                     'checkpoint_parameters_exact':state_equal,'checkpoint_optimizer_exact':optimizer_equal,
                     'checkpoint_output_exact':output_equal,'checkpoint_sha256':checkpoint_digest}
                report['optimizer_checks'].append(row)
                atomic_json(receipt,report)
                if not all((gradient_ok,finite,changed,moments64,state_equal,optimizer_equal,output_equal)):
                    raise ValueError('R3 gradient/optimizer/checkpoint qualification failed: '+json.dumps(row))
                del net,ref,restored,optimizer,restored_optimizer,inputs,target,gradients,reference_gradients,saved,payload
        y=torch.tensor([.1,.2,.4,.8],device='cuda')
        if abs(metrics(y,y)['ause_common_mask'])>1e-12 or metrics(y,-y)['ause_common_mask']<=0:
            raise ValueError('metric oracle or reversed ranking check failed')
        torch.cuda.synchronize()
        report['metric_checks_pass']=True
        report['duration_seconds']=time.monotonic()-started
        report['peak_allocated_gpu_bytes']=torch.cuda.max_memory_allocated()
        report['peak_reserved_gpu_bytes']=torch.cuda.max_memory_reserved()
        report['complete']=True
        atomic_json(receipt,report)
        beat('GPU R3 structural, gradient, checkpoint and metric checks passed in FP64')
    except BaseException as exc:
        report['failure']=str(exc)
        atomic_json(receipt,report)
        raise
    finally:
        configure_convolution()

def run_room(model, dest, doses=(1, 4, 8, 16)):
    m, files = manifest(model)
    if len(files) != 39 or len(m['train']) != 272 or m['checkpoint_iteration'] != 30000:
        raise ValueError('Room manifest differs')
    dest.mkdir(parents=True, exist_ok=False)
    score_ids = [i for i in range(39) if i not in CAL16]
    columns = BASE+CONTEXT+SLOTS
    results = {'protocol': 'room-matched-view-diversity-v1', 'scope': 'development, fixed original Room scene',
               'manifest': m, 'reserve_calibration': [m['held_out'][i] for i in CAL16],
               'score_cameras': [m['held_out'][i] for i in score_ids],
               'total_labeled_centers_per_fit': N_LABELS, 'planned_steps': STEPS,
               'neural_dtype': 'float64', 'precision_revision': 'r3',
               'stored_features_and_normalization_dtype': 'float32',
               'columns': columns, 'arms': {}, 'banks': {}}
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    for dose in doses:
        items = [('room', i, files[i]) for i in CAL16[:dose]]
        bank, y, mu, sd, ym, ys, indices = build_bank(items, N_LABELS, columns)
        results['banks'][str(dose)] = indices
        center = bank[:, :, RADIUS, RADIUS].float()
        # All algorithms use the same stored center precision, sample rows and scaling.
        center = ((center-mu)/sd).clamp(-12, 12)
        x_cpu, y_cpu = center.cpu().numpy(), y.cpu().numpy()
        configs = [('map3', THREE), ('map13', list(range(13)))]
        if dose == 4:
            configs += [('map6_declared', SIX), ('rendered_slots8', list(range(len(columns))))]
        fitted = []
        for label, chosen in configs:
            for kind in ('linear', 'hgbr'):
                if label == 'map6_declared' and kind == 'linear':
                    continue
                tag = f'dose{dose}_{label}_{kind}'
                beat('FIT '+tag)
                begin = time.monotonic()
                reg = LinearRegression() if kind == 'linear' else HistGradientBoostingRegressor(max_iter=150, learning_rate=.3, early_stopping=False, random_state=42, categorical_features=None)
                reg.fit(x_cpu[:, chosen], y_cpu)
                with (dest/(tag+'.pkl')).open('xb') as f:
                    pickle.dump({'model': reg, 'mu': mu.cpu().numpy(), 'sd': sd.cpu().numpy(), 'channels': chosen, 'columns': columns}, f)
                results['arms'][tag] = {'fit_seconds': time.monotonic()-begin, 'per_camera': {}}
                fitted.append((tag, 'cpu_reference', chosen, reg))
            if label == 'map6_declared':
                continue
            kernels = (1,) if label == 'rendered_slots8' else (1,3,5)
            for kernel in kernels:
                for seed in SEEDS:
                    tag = f'dose{dose}_{label}_conv{kernel}_seed{seed}'
                    net, fit_info = fit_neural(bank, y, mu, sd, ym, ys, chosen, kernel, seed, dest, tag)
                    results['arms'][tag] = {**fit_info, 'per_camera': {}}
                    fitted.append((tag, 'neural', chosen, net))
                    atomic_json(dest/'rolling_results.json', results)
        # Read each scored image only once; amortize normalization across all heads.
        for i in score_ids:
            beat(f'SCORE dose {dose} all heads camera {i}')
            xx, yy = load_map(files[i], columns)
            flat = xx.permute(1,2,0).reshape(-1,len(columns))
            flat = ((flat-mu)/sd).clamp(-12,12)
            cpu_cache = {}
            for tag, kind, chosen, net in fitted:
                if kind == 'cpu_reference':
                    key = tuple(chosen)
                    if key not in cpu_cache:
                        cpu_cache[key] = flat[:,chosen].cpu().numpy()
                    prediction = net.predict(cpu_cache[key])
                else:
                    prediction = infer_net(net, xx, chosen, mu, sd, ym, ys)
                results['arms'][tag]['per_camera'][m['held_out'][i]] = metrics(yy,prediction)
            atomic_json(dest/'rolling_results.json',results)
            del xx, yy, flat, cpu_cache
        del fitted
        del bank, y, center, x_cpu, y_cpu
        torch.cuda.empty_cache()
    finalize(dest, results)

def finalize(dest, results):
    check_stop()
    results['means'] = results.get('final_scene_equal_weight_mean') or {k:float(np.mean([v['ause_common_mask'] for v in x['per_camera'].values()])) for k,x in results['arms'].items()}
    results['peak_allocated_gpu_bytes'] = torch.cuda.max_memory_allocated()
    results['peak_reserved_gpu_bytes'] = torch.cuda.max_memory_reserved()
    atomic_json(dest/'results.json', results)
    hashes = {p.name: sha(p) for p in sorted(dest.iterdir()) if p.is_file() and p.name not in ('artifacts.json','COMPLETE')}
    atomic_json(dest/'artifacts.json', hashes)
    (dest/'COMPLETE').write_text('complete\n')
    beat('PREDICTOR_SUITE_COMPLETE')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--dose', type=int, choices=(1,4,8,16))
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    structural_gpu_checks()
    if not args.check_only:
        if not args.model or not args.output:
            raise ValueError('model and output required')
        run_room(args.model, args.output, (args.dose,) if args.dose else (1,4,8,16))

if __name__ == '__main__':
    main()
