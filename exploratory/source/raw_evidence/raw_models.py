"""Small heads over raw pre-render source evidence and actual novel-ray records."""
import math
import torch
from torch import nn
from raw_data import flat_features

def moments(values, mask=None):
    rows = values.reshape(-1, values.shape[-1])
    if mask is not None:
        rows = rows[mask.reshape(-1)]
    if not len(rows):
        return torch.zeros(values.shape[-1], device="cuda"), torch.ones(values.shape[-1], device="cuda")
    return rows.mean(0), rows.std(0, unbiased=False).clamp_min(.05)

def masked_weights(logits, mask, axis):
    weights = logits.masked_fill(~mask, -1e9).softmax(axis) * mask
    return weights / weights.sum(axis, keepdim=True).clamp_min(1e-20)

class Normalize(nn.Module):
    def __init__(self, data, fit=True):
        super().__init__()
        masks = {"raw": data["probe_mask"],
                 "geometry": data["ray_mask"][:, :, None].expand(data["geometry"].shape[:-1]),
                 "ray": data["ray_mask"], "global": None}
        for key in ("raw","geometry","ray","global"):
            mean, std = (moments(data[key], masks[key]) if fit else
                         (torch.zeros(data[key].shape[-1], device="cuda"), torch.ones(data[key].shape[-1], device="cuda")))
            self.register_buffer(key+"_mean", mean)
            self.register_buffer(key+"_std", std)

    def forward(self, data):
        norm = {key: data[key] for key in data}
        for key in ("raw","geometry","ray","global"):
            norm[key] = (data[key]-getattr(self,key+"_mean"))/getattr(self,key+"_std")
        norm["raw"] = norm["raw"] * data["probe_mask"][..., None]
        norm["geometry"] = norm["geometry"] * data["ray_mask"][:, :, None, None]
        norm["ray"] = norm["ray"] * data["ray_mask"][..., None]
        return norm

class FlatHead(nn.Module):
    def __init__(self, data, fit=True):
        super().__init__()
        x = flat_features(data)
        mean, std = (moments(x) if fit else (torch.zeros(x.shape[1],device="cuda"),torch.ones(x.shape[1],device="cuda")))
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.layers = nn.Sequential(nn.Linear(x.shape[1],256), nn.ReLU(),
                                    nn.Linear(256,128), nn.ReLU(), nn.Linear(128,1))

    def forward(self, data):
        x = (flat_features(data)-self.mean)/self.std
        return torch.nn.functional.softplus(self.layers(x).squeeze(-1))

    def initialize_output(self, target_mean):
        nn.init.constant_(self.layers[-1].bias, math.log(math.expm1(max(target_mean,1e-4))))

class Hierarchy(nn.Module):
    def __init__(self, data, footprint_attention=False, ray_attention=False, fit=True):
        super().__init__()
        self.norm = Normalize(data, fit=fit)
        self.footprint_attention = footprint_attention
        self.ray_attention = ray_attention
        Q = data["raw"].shape[-2]
        if footprint_attention:
            self.probe = nn.Sequential(nn.Linear(9,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
            self.probe_score = nn.Sequential(nn.Linear(42,32),nn.ReLU(),nn.Linear(32,1))
            self.foot = nn.Linear(32,64)
        else:
            self.foot = nn.Sequential(nn.Linear(Q*9,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.view_value = nn.Sequential(nn.Linear(74,64),nn.ReLU(),nn.Linear(64,64))
        self.view_score = nn.Sequential(nn.Linear(74,32),nn.ReLU(),nn.Linear(32,1))
        self.ray_value = nn.Sequential(nn.Linear(73,64),nn.ReLU(),nn.Linear(64,64))
        if ray_attention:
            self.ray_score = nn.Sequential(nn.Linear(73,32),nn.ReLU(),nn.Linear(32,1))
        self.head = nn.Sequential(nn.Linear(73,64),nn.ReLU(),nn.Linear(64,1))

    def forward(self, data):
        x = self.norm(data)
        probe_input = torch.cat((x["raw"], data["probe_mask"][...,None].float()), -1)
        if self.footprint_attention:
            probe_value = self.probe(probe_input)
            pose = x["geometry"][...,None,:].expand(*probe_value.shape[:-1],10)
            score = self.probe_score(torch.cat((probe_value,pose),-1)).squeeze(-1)
            weight = masked_weights(score, data["probe_mask"], -1)
            foot = self.foot((probe_value*weight[...,None]).sum(-2))
        else:
            foot = self.foot(probe_input.flatten(-2))
        # Query direction/distance in geometry conditions every view score.
        view_input = torch.cat((foot,x["geometry"]),-1)
        weight = masked_weights(self.view_score(view_input).squeeze(-1), data["view_mask"], -1)
        gaussian = (self.view_value(view_input)*weight[...,None]).sum(-2)
        coverage = data["view_mask"].float().mean(-1,keepdim=True)
        ray_input = torch.cat((gaussian,x["ray"],coverage),-1)
        ray_value = self.ray_value(ray_input)
        physical_mass = data["ray"][...,2] * data["ray_mask"]
        if self.ray_attention:
            score = self.ray_score(ray_input).squeeze(-1)+physical_mass.clamp_min(1e-20).log()
            weight = masked_weights(score,data["ray_mask"] & (physical_mass>0),-1)
            pooled = (ray_value*weight[...,None]).sum(-2)*physical_mass.sum(-1,keepdim=True)
        else:
            pooled = (ray_value*physical_mass[...,None]).sum(-2)
        return torch.nn.functional.softplus(self.head(torch.cat((pooled,x["global"]),-1)).squeeze(-1))

    def initialize_output(self, target_mean):
        nn.init.constant_(self.head[-1].bias, math.log(math.expm1(max(target_mean,1e-4))))

def build_head(kind, data, fit_normalizer=True):
    if kind == "flat_mlp":
        return FlatHead(data, fit=fit_normalizer).cuda()
    if kind not in ("view_attention","footprint_attention","ray_attention"):
        raise RuntimeError("Unknown raw head")
    return Hierarchy(data, footprint_attention=kind=="footprint_attention",
                     ray_attention=kind=="ray_attention", fit=fit_normalizer).cuda()
