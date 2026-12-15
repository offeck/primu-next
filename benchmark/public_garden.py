"""Read the INRIA Garden checkpoint and small metadata without downloading models.zip."""
import ast
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip"
MTIME="Wed, 05 Jul 2023 22:10:27 GMT"
SIZE=14660630999
BLOCK=2*1024**2
BUDGET=2*1024**3

class Archive(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.block=-1
        self.data=b""
        self.total=0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos=(0,self.pos,SIZE)[whence]+offset
        if not 0<=self.pos<=SIZE: raise OSError("seek outside source")
        return self.pos
    def read(self, size=-1):
        left=min(SIZE-self.pos,size if size>=0 else SIZE-self.pos)
        if left>16*BLOCK: raise OSError("bounded read exceeded")
        out=[]
        while left:
            chunk=self.pos//BLOCK
            off=self.pos%BLOCK
            if chunk!=self.block:
                lo=chunk*BLOCK
                hi=min(SIZE,lo+BLOCK)-1
                if self.total+hi-lo+1>BUDGET: raise OSError("download cap exceeded")
                headers={"Range":f"bytes={lo}-{hi}","Accept-Encoding":"identity","If-Unmodified-Since":MTIME}
                request=urllib.request.Request(URL,headers=headers)
                with urllib.request.urlopen(request,timeout=45) as r:
                    if (r.status!=206 or r.headers.get("Content-Range")!=f"bytes {lo}-{hi}/{SIZE}"
                        or r.headers.get("Last-Modified")!=MTIME):
                        raise OSError("publisher range or version mismatch")
                    self.data=r.read(hi-lo+2)
                    if len(self.data)!=hi-lo+1: raise OSError("unexpected response length")
                self.block=chunk
                self.total+=len(self.data)
            take=min(left,len(self.data)-off)
            out.append(self.data[off:off+take])
            left-=take
            self.pos+=take
        return b"".join(out)

def parse_cfg(text):
    tree=ast.parse(text.strip(),mode="eval").body
    if not (isinstance(tree,ast.Call) and isinstance(tree.func,ast.Name)
            and tree.func.id=="Namespace" and not tree.args):
        raise ValueError("unrecognized 3DGS cfg_args")
    return {k.arg:ast.literal_eval(k.value) for k in tree.keywords}

def beat(msg):
    p=os.environ.get("PRIMU_HEARTBEAT")
    if p:
        q=Path(p)
        temp=q.with_name(q.name+".tmp")
        temp.write_text(msg+"\n")
        temp.replace(q)

def main(dest):
    ra=Archive()
    with zipfile.ZipFile(ra) as z:
        picks=[it for it in z.infolist() if "garden" in PurePosixPath(it.filename).parts
               and it.filename.endswith("/point_cloud/iteration_30000/point_cloud.ply")]
        if len(picks)!=1 or picks[0].file_size>1536*1024**2: raise ValueError("unexpected Garden PLY")
        ply=picks[0]
        prefix=ply.filename.rsplit("/point_cloud/",1)[0]
        available={i.filename for i in z.infolist() if i.filename.startswith(prefix+"/")}
        meta={"url":URL,"last_modified":MTIME,"archive_size":SIZE,"ply_path":ply.filename,
              "ply_crc32":f"{ply.CRC:08x}","ply_size":ply.file_size,
              "small_names":[x for x in sorted(available) if x.rsplit("/",1)[-1] in ("cfg_args","cameras.json","results.json")]}
        key=prefix+"/cfg_args"
        if key in available and z.getinfo(key).file_size<10000:
            cfg=parse_cfg(z.read(key).decode())
            meta["training_config"]={k:cfg.get(k) for k in ("eval","images","resolution","sh_degree","white_background")}
        key=prefix+"/cameras.json"
        if key in available and z.getinfo(key).file_size<1024**2:
            cameras=json.loads(z.read(key))
            meta["camera_names"]=[c["img_name"] for c in cameras]
        if dest=="--list":
            print(json.dumps(meta,indent=2))
            return
        model=Path(dest)
        out=model/"point_cloud"/"iteration_30000"/"point_cloud.ply"
        out.parent.mkdir(parents=True,exist_ok=False)
        h=hashlib.sha256()
        with z.open(ply) as a,out.open("xb") as b:
            while data:=a.read(BLOCK):
                b.write(data)
                h.update(data)
                beat(f"checkpoint bytes {b.tell()} / {ply.file_size}")
        meta["ply_sha256"]=h.hexdigest()
        meta["network_bytes"]=ra.total
        (model/"public_checkpoint.json").write_text(json.dumps(meta,indent=2))
        # Never evaluate or forward the archive's publisher-local source paths.
        (model/"cfg_args").write_text("Namespace()\n")

if __name__=="__main__":
    main(sys.argv[1])
