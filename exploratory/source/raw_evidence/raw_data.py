"""Assemble actual source probes and native ray records; no target label input."""
from pathlib import Path
import numpy as np
import torch

def gather_axis(tensor, index, axis):
    shape = list(tensor.shape)
    shape[axis] = index.shape[-1]
    while index.ndim < tensor.ndim:
        index = index.unsqueeze(-1)
    return torch.gather(tensor, axis, index.expand(shape))

class Evidence:
    def __init__(self, work, manifest):
        self.work = Path(work)
        self.manifest = manifest
        self.history = np.load(self.work / "raw_source.npy", mmap_mode="r")
        if list(self.history.shape) != manifest["source_shape"] or self.history.dtype != np.float32:
            raise RuntimeError("Raw source cache shape/type differs")
        with np.load(self.work / "raw_geometry.npz", allow_pickle=False) as g:
            self.xyz = torch.from_numpy(g["xyz"]).cuda()
            self.centers = torch.from_numpy(g["source_centers"]).cuda()
            self.matrices = torch.from_numpy(g["source_world_view"]).cuda()
            self.radius = float(g["radius"])
            self.frozen = int(g["frozen_parameters"])

    @torch.no_grad()
    def assemble(self, packet_path, views, probes, rays):
        if (views, probes, rays) not in ((8,1,4), (8,4,4), (32,4,4), (32,4,8)):
            raise RuntimeError("Unregistered raw evidence budget")
        with np.load(packet_path, allow_pickle=False) as d:
            packet = {k: torch.from_numpy(d[k]).cuda() for k in
                      ("ids", "ray", "mass", "center", "pred_rgb", "xy")}
        # Select highest contribution mass first, then restore the native depth order.
        indices = packet["ray"][..., 2].argsort(dim=1, descending=True, stable=True)[:, :rays]
        indices = indices.sort(dim=1).values
        ids = gather_axis(packet["ids"], indices, 1)
        ray = gather_axis(packet["ray"], indices, 1).clone()
        ray_mask = ids >= 0
        safe = ids.clamp_min(0).long()
        cpu_ids = safe.cpu().numpy()
        slots = self.manifest["source8_slots_in32"] if views == 8 else list(range(32))
        # This is data gathering/I/O only; all statistics and geometry use CUDA.
        copied = np.stack([np.asarray(self.history[v, cpu_ids, :probes, :]) for v in slots], axis=2)
        raw = torch.from_numpy(copied).cuda()
        raw = raw * ray_mask[:, :, None, None, None]
        xyz = self.xyz[safe]
        centers = self.centers[slots]
        delta = xyz[:, :, None, :] - centers[None, None, :, :]
        source_distance = delta.norm(dim=-1).clamp_min(1e-8)
        source_direction = delta / source_distance[..., None]
        query_delta = xyz - packet["center"]
        query_distance = query_delta.norm(dim=-1).clamp_min(1e-8)
        query_direction = query_delta / query_distance[..., None]
        cosine = (source_direction * query_direction[:, :, None, :]).sum(-1).clamp(-1, 1)
        matrices = self.matrices[slots]
        source_depth = torch.einsum("nrc,vc->nrv", xyz, matrices[:, :3, 2]) + matrices[:, 3, 2]
        geometry = torch.cat((
            cosine[..., None],
            torch.log1p(source_distance / self.radius)[..., None],
            torch.log1p(query_distance / self.radius)[:, :, None, None].expand(-1,-1,views,-1),
            source_direction,
            query_direction[:, :, None, :].expand(-1,-1,views,-1),
            torch.log1p(source_depth.clamp_min(0) / self.radius)[..., None]), -1)
        geometry *= ray_mask[:, :, None, None]
        probe_mask = raw[..., 0] > 0
        view_mask = probe_mask.any(-1)
        # Sorted fixed-width baselines get strongest angular matches first.
        # Missing views have stable terminal slots; no source residual sorts a view.
        angle = cosine.masked_fill(~view_mask, -2.)
        order = angle.argsort(dim=2, descending=True, stable=True)
        raw = gather_axis(raw, order, 2)
        geometry = gather_axis(geometry, order, 2)
        probe_mask = gather_axis(probe_mask, order, 2)
        view_mask = gather_axis(view_mask, order, 2)
        ray[..., 3] = torch.log1p(ray[..., 3].clamp_min(0) / self.radius)
        retained = ray[..., 2].sum(1)
        total = packet["mass"][:, 0]
        if bool((retained > total + 1e-5).any()):
            raise RuntimeError("Selected ray mass exceeds full opacity")
        global_features = torch.cat((total[:, None], retained[:, None],
            (total-retained).clamp_min(0)[:, None],
            torch.log1p(packet["mass"][:, 2])[:, None], packet["pred_rgb"], packet["xy"]), 1)
        result = {"raw": raw, "geometry": geometry, "ray": ray,
                  "probe_mask": probe_mask, "view_mask": view_mask,
                  "ray_mask": ray_mask, "global": global_features}
        if not all(torch.isfinite(result[k]).all() for k in ("raw","geometry","ray","global")):
            raise RuntimeError("Nonfinite assembled raw evidence")
        return result

def concatenate(parts):
    return {key: torch.cat([p[key] for p in parts], 0) for key in parts[0]}

def subset(data, index):
    return {key: value[index] for key, value in data.items()}

def flat_features(data):
    probes = torch.cat((data["raw"], data["probe_mask"][..., None].float()), -1).flatten(-2)
    views = torch.cat((probes, data["geometry"], data["view_mask"][..., None].float()), -1)
    rays = torch.cat((views.flatten(-2), data["ray"], data["ray_mask"][..., None].float()), -1)
    return torch.cat((rays.flatten(1), data["global"]), 1)

def summary_features(data):
    raw, geom = data["raw"], data["geometry"]
    mask = data["probe_mask"].float()
    weights = torch.exp(8*(geom[..., 0]-1))[..., None] * raw[..., 2] * mask
    mass = weights.sum((-2,-1), keepdim=True)
    uniform = mask / mask.sum((-2,-1), keepdim=True).clamp_min(1)
    weights = torch.where(mass > 0, weights/mass.clamp_min(1e-20), uniform)
    mean = (weights[..., None] * raw).sum((-3,-2))
    variance = (weights[..., None]*(raw-mean[:, :, None, None])**2).sum((-3,-2))
    maximum = raw.masked_fill(~data["probe_mask"][...,None], float("-inf")).amax((-3,-2))
    maximum = torch.where(torch.isfinite(maximum), maximum, 0)
    view_weight = weights.sum(-1)
    pose = (view_weight[..., None] * geom).sum(-2)
    coverage = torch.stack((mask.mean((-2,-1)), data["view_mask"].float().mean(-1)), -1)
    each = torch.cat((mean, variance.clamp_min(0).sqrt(), maximum, pose, coverage,
                      data["ray"], data["ray_mask"][...,None].float()), -1)
    return torch.cat((each.flatten(1), data["global"]), 1)
