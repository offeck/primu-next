"""Room poses and strictly selected image ranges. No scene URL or 3D point file is opened."""
import json
import math
import os
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.io import read_file, decode_jpeg, ImageReadMode
from scene.colmap_loader import qvec2rotmat
from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"multiscene"))
from seed_tracks import parse, audit_bytes, id_pin, ELIGIBLE
from assets import Archive, atomic_json, heartbeat, sha, digest, require, MiB

AUDIT_SHA256 = "69857d62aeaf269e23070e6bfd06429f36a7c1309ad3cf5196d77dc739128787"
SEEDS = (0,8,136,144)
COHORT = tuple(range(0,272,4))
CAL = (0,2,4,6)
MILESTONES = (4,8,12,16,20)
POLICIES = ("random","pose","coverage","error")
SEED_NAMES = ("DSCF4668","DSCF4677","DSCF4823","DSCF4832")
CAMERAS = "affcfac9e8af524b36c6acdffa6d0bb19a1c3c05833f40d2453e28083058b0ba"
IMAGES = "92833c78b3f0ddc41e7027b573e201f2527b9945a0d693f3e866f4769d6f03c4"
ROSTER = "89c3ce72541b950054cb502e9da3c3a4b358bb3042a5e250195eff7a7f6ac000"
W,H = 1557,1038


class Inputs:
    """One reader per isolated policy. On evaluation a lock authorizes a fixed union."""
    def __init__(self, path, beat):
        self.path, self.beat = path, beat
        path.mkdir(parents=True,exist_ok=False)
        self.archive = Archive(False)
        self.z = zipfile.ZipFile(self.archive)
        # Exact ZIP member windows. The ordinary range downloader's broad
        # prefetch would risk reading a neighboring unacquired JPEG.
        raw = self.member("room/sparse/0/cameras.bin",64)
        require(sha(raw)==CAMERAS,"unexpected intrinsics")
        n,ident,model,w,h,fx,fy,cx,cy = struct.unpack("<QiiQQ4d",raw)
        require((n,ident,model,w,h)==(1,1,1,3114,2075),"unexpected Room pinhole metadata")
        self.raw_k = (fx,fy,cx,cy,w,h)
        info = self.member("room/sparse/0/images.bin",42160651)
        require(sha(info)==IMAGES,"unexpected pose/track metadata")
        poses, self.tracks, audit = parse(info)
        self.audit = audit_bytes(audit)
        self.track_summary = audit["summary"]
        require(tuple(self.track_summary["seeds"]) == SEED_NAMES
                and len(self.audit)==1300581 and sha(self.audit)==AUDIT_SHA256,
                "changed complete seed metadata audit")
        cameras = {}
        for key,row in poses.items():
            R = qvec2rotmat(np.asarray(row[1:5])).T
            T = np.asarray(row[5:8])
            mx,my = focal2fov(fx,w),focal2fov(fy,h)
            view = torch.as_tensor(getWorld2View2(R,T),device="cuda").T
            proj = getProjectionMatrix(znear=.01,zfar=100.,fovX=mx,fovY=my).T.cuda()
            # Geometry-only record. A missing RGB attribute is deliberate.
            cameras[key] = SimpleNamespace(image_name=key,image_width=W,image_height=H,depth=None,
                camera_center=view.inverse()[3,:3],world_view_transform=view,
                full_proj_transform=view@proj,FoVx=mx,FoVy=my)
        names = sorted(cameras)
        require(sha(json.dumps(names,separators=(",",":")).encode())==ROSTER,"roster mismatch")
        self.train = [cameras[key] for i,key in enumerate(names) if i%8]
        self.held = [cameras[key] for key in names[::8]]
        require(tuple(self.train[i].image_name for i in SEEDS)==SEED_NAMES
                and len(self.held)==39 and len(self.train)==272,"seed or split identity mismatch")
        self.log = []
        self.selected = []
        self.test_allowed = False

    def member(self, name, maximum):
        info = self.z.getinfo(name)
        require(not info.is_dir() and info.file_size<=maximum,"unexpected member size")
        self.archive.windows = []
        self.archive.buf = b""
        self.archive.permit(self.z,{name})
        require(len(self.archive.windows)==1,"one exact member expected")
        start,end = self.archive.windows[0]
        require(start==info.header_offset,"incorrect ZIP range")
        with self.z.open(info) as f:
            data = b"".join(iter(lambda:f.read(MiB), b""))
        require(len(data)==info.file_size,"partial ZIP member")
        return data

    def acquire(self, role, index):
        self.beat(f"read authorized {role} {index}")
        if role=="source":
            require(index in COHORT and index in self.selected,"candidate has not been selected")
            cam = self.train[index]
        elif role=="cal":
            require(index in CAL,"calibration id mismatch")
            cam = self.held[index]
        elif role=="test":
            require(self.test_allowed and index not in CAL,"test access before lock")
            cam = self.held[index]
        else:
            raise RuntimeError("unsupported acquisition role")
        require(not hasattr(cam,"original_image"),"image already opened")
        name = cam.image_name+".JPG"
        raw = self.member("room/images_2/"+name,8*MiB)
        encoded = torch.frombuffer(bytearray(raw),dtype=torch.uint8)
        rgb = decode_jpeg(encoded, mode=ImageReadMode.RGB,device="cuda",apply_exif_orientation=False)
        require(rgb.is_cuda and tuple(rgb.shape)==(3,H,W),"GPU JPEG format or size mismatch")
        cam.original_image = rgb.float().div_(255)
        self.log.append(dict(role=role,index=index,name=cam.image_name,sha256=sha(raw),
                             member_window=self.archive.windows[0][:],selected_count=len(self.selected)))

    def close(self):
        self.z.close()
        self.archive.close()


@torch.no_grad()
def triangulate(data):
    """Solve point-to-ray least squares on CUDA. Track numbers are only join keys."""
    ids = sorted({t for values in data.tracks.values() for t in values
                  if sum(t in q for q in data.tracks.values())>1})
    require(len(ids)==2925 and id_pin(ids)==ELIGIBLE,"seed track join changed")
    observations = [[data.tracks[name].get(t,(-1.,-1.)) for t in ids] for name in SEED_NAMES]
    uv = torch.tensor(observations,dtype=torch.float64,device="cuda")
    fx,fy,cx,cy,w,h = data.raw_k
    active = (uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)
    present = torch.tensor([[t in data.tracks[name] for t in ids] for name in SEED_NAMES],
                           dtype=torch.bool,device="cuda")
    require(torch.equal(active,present) and (active.sum(0)>=2).all(),
            "a retained observation is absent or out of frame")
    rays = torch.stack([(uv[...,0]-cx)/fx,(uv[...,1]-cy)/fy,torch.ones_like(uv[...,0])],-1)
    cams = [data.train[i] for i in SEEDS]
    views = torch.stack([cam.world_view_transform.T.double() for cam in cams])
    centers = views.inverse()[:,:3,3]
    R = views[:,:3,:3]
    direction = F.normalize(rays@R,dim=-1)
    outer = direction.unsqueeze(-1)*direction.unsqueeze(-2)
    proj = (torch.eye(3,device="cuda",dtype=torch.float64)-outer)*active[...,None,None]
    lhs = proj.sum(0)
    rhs = (proj@centers[:,None,:,None]).sum(0)
    solved, status = torch.linalg.solve_ex(lhs,rhs)
    xyz = solved[:,:,0]
    aligned = torch.einsum("inc,jnc->ijn",direction,direction).abs()
    proper = ((aligned<=math.cos(math.radians(1))) & active[:,None,:] & active[None,:,:]).any(dim=(0,1))
    v = xyz[None]@R.transpose(1,2)+views[:,None,:3,3]
    z = v[:,:,2]
    reproj = torch.stack((fx*v[:,:,0]/z+cx,fy*v[:,:,1]/z+cy),-1)
    diff = (reproj-uv).norm(dim=-1)
    ok = proper & (active.sum(0)>=2) & (status==0) & torch.isfinite(xyz).all(-1)
    ok &= (~active | ((z>.01)&(diff<=3))).all(0)
    require(ok.sum().item()>=128,"insufficient qualified seed geometry")
    valid_ids = [t for t,keep in zip(ids,ok.cpu().tolist()) if keep]
    failures = {"ray_separation": ~proper, "singular": status!=0,
                "nonfinite": ~torch.isfinite(xyz).all(-1),
                "depth": (active & ~(z>.01)).any(0),
                "reprojection": (active & ~(diff<=3)).any(0)}
    rejected = {key:[t for t,flag in zip(ids,mask.cpu().tolist()) if flag]
                for key,mask in failures.items()}
    require(set(ids)-set(valid_ids)==set().union(*map(set,rejected.values())),
            "unaccounted triangulation rejection")
    grid = uv.clone()
    grid[...,0] = 2*grid[...,0]/w-1
    grid[...,1] = 2*grid[...,1]/h-1
    samples = F.grid_sample(torch.stack([c.original_image for c in cams]),grid.float()[:,:,None],
                            mode="bilinear",padding_mode="border",align_corners=False)
    color = (samples[:,:,:,0].transpose(1,2)*active[...,None]).sum(0)/active.sum(0).clamp_min(1)[:,None]
    xyz = xyz[ok].float().contiguous()
    color = color[ok].contiguous()
    idx = torch.tensor(ids,device="cuda",dtype=torch.long)[ok]
    key = sha(idx.cpu().numpy().tobytes())
    seed_scale = float(torch.cdist(centers,centers).max())
    require(seed_scale>0 and torch.isfinite(color).all(), "degenerate seeds")
    require(key==id_pin(valid_ids) and len(xyz)==len(valid_ids),"changed accepted row lineage")
    result = dict(valid=len(xyz),joined=len(ids),raw_shared=3099,track_indices_sha256=key,
                  seed_baseline=seed_scale,seed_audit_sha256=AUDIT_SHA256,
                  track_summary=data.track_summary,valid_ids=valid_ids,geometry_rejections=rejected,
                  max_reprojection=float(diff.masked_fill(~active,0)[:,ok].max()),
                  xyz_sha256=sha(xyz.cpu().numpy().tobytes()),
                  color_sha256=sha(color.cpu().numpy().tobytes()))
    return xyz,color,result
