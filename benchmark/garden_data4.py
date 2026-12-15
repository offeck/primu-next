"""Download only author-published Garden / images_4 and COLMAP files."""
import hashlib
import io
import json
import os
import re
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL="https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
ETAG='"cef2ef3aeaf0c062dbe65130bc249870"'
LENGTH=12535427936
BLOCK=1024**2
BUDGET=768*1024**2
NAME=re.compile(r"^(?:[^/]+/)?garden/(?:images_4/[^/]+\.(?:png|jpe?g)|sparse/0/(?:cameras|images|points3D)\.bin)$",re.I)

class PublicArchive(io.RawIOBase):
    def __init__(self):
        self.pos=0
        self.block=-1
        self.buffer=b""
        self.total=0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos=(0,self.pos,LENGTH)[whence]+offset
        if not 0<=pos<=LENGTH:
            raise OSError("seek outside archive")
        self.pos=pos
        return pos

    def read(self, size=-1):
        left=min(LENGTH-self.pos,size if size>=0 else LENGTH-self.pos)
        if left>16*BLOCK:
            raise OSError("unbounded read rejected")
        pieces=[]
        while left:
            block=self.pos//BLOCK
            off=self.pos%BLOCK
            if block!=self.block:
                lo=block*BLOCK
                hi=min(lo+BLOCK,LENGTH)-1
                if self.total+hi-lo+1>BUDGET:
                    raise OSError("Garden archive transfer exceeded cap")
                req=urllib.request.Request(URL,headers={"Range":f"bytes={lo}-{hi}","If-Match":ETAG,
                                                       "Accept-Encoding":"identity"})
                with urllib.request.urlopen(req,timeout=30) as resp:
                    if (resp.status!=206 or resp.headers.get("ETag")!=ETAG or
                        resp.headers.get("Content-Range")!=f"bytes {lo}-{hi}/{LENGTH}"):
                        raise OSError("publisher range/identity mismatch")
                    got=resp.read(hi-lo+2)
                    if len(got)!=hi-lo+1:
                        raise OSError("unexpected response length")
                self.total+=len(got)
                self.buffer=got
                self.block=block
            take=min(left,len(self.buffer)-off)
            pieces.append(self.buffer[off:off+take])
            left-=take
            self.pos+=take
        return b"".join(pieces)

def main(dest):
    ra=PublicArchive()
    with zipfile.ZipFile(ra) as z:
        selected=[]
        for info in z.infolist():
            if NAME.fullmatch(info.filename):
                parts=PurePosixPath(info.filename).parts
                rel=PurePosixPath(*parts[parts.index("garden")+1:])
                selected.append((rel,info))
        sizes=sum(x.file_size for _,x in selected)
        if len(set(p for p,_ in selected))!=len(selected) or not 53<=len(selected)<=350 or sizes>BUDGET:
            raise ValueError(f"unexpected Garden archive roster: {len(selected)}, {sizes}")
        sparse={p.name for p,_ in selected if p.parts[0]=="sparse"}
        if sparse!={"cameras.bin","images.bin","points3D.bin"}:
            raise ValueError(f"unexpected COLMAP roster: {sparse}")
        print(json.dumps({"files":len(selected),"size":sizes,"metadata_bytes":ra.total,"sample":[str(p) for p,_ in selected[:4]]}))
        if dest=="--list":
            return
        dest=Path(dest)
        dest.mkdir(parents=True,exist_ok=False)
        files={}
        for i,(p,item) in enumerate(sorted(selected,key=lambda x:x[0])):
            out=dest.joinpath(*p.parts)
            out.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256()
            with z.open(item) as a,out.open("xb") as b:
                while data:=a.read(BLOCK):
                    h.update(data)
                    b.write(data)
            files[str(p)]=h.hexdigest()
            if "PRIMU_HEARTBEAT" in os.environ and i%8==0:
                q=Path(os.environ["PRIMU_HEARTBEAT"])
                t=q.with_suffix(".tmp")
                t.write_text(f"data {i+1}/{len(selected)}\n")
                t.replace(q)
        (dest/"publisher_manifest.json").write_text(json.dumps({"url":URL,"etag":ETAG,"files":files,
          "transfer_bytes":ra.total},sort_keys=True,indent=2))

if __name__=="__main__":
    main(sys.argv[1])
