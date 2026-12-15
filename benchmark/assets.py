"""Pinned archive I/O for the SH1 cross-scene revision. No argument-driven URLs."""
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
from http.client import IncompleteRead

HERE = Path(__file__).resolve().parent
import public_garden as published
import garden_data4 as photos

PROTOCOL = "primu-ms-sh1-v1"
ROLES = {"train": ["garden", "bicycle", "counter", "kitchen"],
         "dev": ["room"], "final": ["bonsai", "stump"]}
PINS = json.loads((HERE / "PINS.json").read_text())
MiB = 1 << 20
sha = lambda b: hashlib.sha256(b).hexdigest()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(2*MiB):
            h.update(chunk)
    return h.hexdigest()


def heartbeat(message):
    dst = Path(os.environ["PRIMU_HEARTBEAT"])
    if (dst.parent / "STOP").exists():
        raise InterruptedError("STOP requested")
    tmp = dst.with_name(dst.name + ".ms.tmp")
    tmp.write_text(message + "\n")
    tmp.replace(dst)


def atomic_json(path, obj):
    tmp = path.with_name(path.name+".part")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def verify_role(scene, phase, lock, expected):
    require(scene in ROLES.get(phase, []) and PINS[scene]["phase"] == phase,
            "scene and export phase are incompatible")
    if phase == "train":
        require(not lock and not expected, "source exports precede the model lock")
        return None
    require(lock and expected and re.fullmatch("[a-f0-9]{64}", expected), "missing model lock")
    lock = Path(lock)
    require(lock.is_file() and not lock.is_symlink() and 0 < lock.stat().st_size <= MiB,
            "invalid lock path")
    data = lock.read_bytes()
    require(sha(data) == expected, "predictor lock hash mismatch")
    state = json.loads(data)
    require(state.get("protocol") == PROTOCOL and state.get("complete") is True
            and all(state.get(key) == value for key, value in ROLES.items()),
            "incomplete predictor lock or incompatible scene roles")
    artifacts = state.get("artifacts")
    require(isinstance(artifacts, dict) and 0 < len(artifacts) <= 512,
            "expected trained models and preprocessing artifacts")
    root = lock.parent.resolve()
    for name, value in artifacts.items():
        p = root / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts
                and not p.is_symlink() and p.is_file() and root in p.resolve().parents
                and p.resolve() != lock.resolve() and p.stat().st_size > 0
                and digest(p) == value, "lock artifact failed verification")
    require("model_roster.json" in artifacts, "no trained model roster")
    roster = root/"model_roster.json"
    require(roster.stat().st_size <= MiB, "oversize roster")
    rows = json.loads(roster.read_bytes())
    wanted = {}
    for dose in ("four_each","all_source"):
        for label, channels in (("map3",[6,4,11]),("map13",list(range(13)))):
            prefix = f"{dose}_{label}_"
            for name in ("linear","hgbr"):
                wanted[prefix+name] = (name, channels, None)
            for k in (1,3,5):
                for seed in (42,43,44):
                    wanted[f"{prefix}conv{k}_seed{seed}"] = ("neural", channels, k)
    require(len(rows) == len(wanted) and {r["tag"] for r in rows} == set(wanted),
            "expected complete 44-model roster")
    for row in rows:
        kind, channels, k = wanted[row["tag"]]
        ext = "pt" if kind=="neural" else "pkl"
        require(row["path"] == f"models/{row['tag']}.{ext}" and row["path"] in artifacts
                and row["kind"] == kind and row["channels"] == channels
                and row.get("kernel") == k, "unexpected model inventory")
    return expected


class Archive(io.RawIOBase):
    """Seekable ZIP. Only prefetch inside a consecutive run of permitted members."""
    def __init__(self, models):
        self.pos = self.start = self.total = 0
        self.buf = b""
        self.windows = []
        if models:
            self.url, self.size = published.URL, published.SIZE
            self.header = {"If-Unmodified-Since": published.MTIME}
            self.expected = ("Last-Modified", published.MTIME)
            self.limit = published.BUDGET
        else:
            self.url, self.size = photos.URL, photos.LENGTH
            self.header = {"If-Match": photos.ETAG}
            self.expected = ("ETag", photos.ETAG)
            self.limit = photos.BUDGET

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        require(0 <= pos <= self.size, "archive seek outside bounds")
        self.pos = pos
        return pos

    def permit(self, z, names):
        rows = sorted(z.infolist(), key=lambda i: i.header_offset)
        require(len(rows) == len({i.filename for i in rows}), "duplicate ZIP filename")
        for idx, item in enumerate(rows):
            if item.filename not in names:
                continue
            start = item.header_offset
            end = rows[idx+1].header_offset if idx+1 < len(rows) else z.start_dir
            require(0 <= start < end <= z.start_dir, "invalid member ordering")
            if self.windows and self.windows[-1][1] == start:
                self.windows[-1][1] = end
            else:
                self.windows.append([start, end])

    def _fetch(self, n):
        p = self.pos
        if self.windows:
            end = next((b for a, b in self.windows if a <= p < b), None)
            require(end is not None, "attempted read outside selected members")
            n = min(end-p, 8*MiB)
        else:
            require(p >= self.size-8*MiB, "unexpected ZIP directory location")
        hi = p+n-1
        req = urllib.request.Request(self.url, headers={**self.header,
               "Range": f"bytes={p}-{hi}", "Accept-Encoding": "identity"})
        for attempt in range(3):
            require(self.total+n <= self.limit, "archive network budget exceeded")
            self.total += n
            heartbeat(f"archive read {self.total}/{self.limit}")
            try:
                with urllib.request.urlopen(req, timeout=40) as r:
                    key, value = self.expected
                    require(r.status == 206 and r.headers.get(key) == value
                            and r.headers.get("Content-Range") == f"bytes {p}-{hi}/{self.size}",
                            "archive range or publisher identity differs")
                    data = r.read(n+1)
                    if len(data) != n:
                        raise OSError("incomplete range")
                    self.start, self.buf = p, data
                    return
            except (OSError, urllib.error.URLError, IncompleteRead):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    def read(self, size=-1):
        left = min(self.size-self.pos, size if size >= 0 else self.size-self.pos)
        require(0 <= left <= 16*MiB, "unbounded archive read")
        parts = []
        while left:
            if not self.start <= self.pos < self.start + len(self.buf):
                self._fetch(left)
            off = self.pos-self.start
            take = min(left, len(self.buf)-off)
            parts.append(self.buf[off:off+take])
            left -= take
            self.pos += take
        return b"".join(parts)


@contextmanager
def scene_inputs(scene, path):
    """Check all roster metadata before fetching the checkpoint body or photographs."""
    pin = PINS[scene]
    model, data = Archive(True), Archive(False)
    with model, data, zipfile.ZipFile(model) as zm, zipfile.ZipFile(data) as zd:
        key = scene + "/point_cloud/iteration_30000/point_cloud.ply"
        ply = zm.getinfo(key)
        require(ply.file_size == pin["ply"] and f"{ply.CRC:08x}" == pin["crc"],
                "unexpected checkpoint member")
        model.permit(zm, {scene+"/cameras.json", scene+"/cfg_args"})
        def meta(name, field):
            info = zm.getinfo(scene+"/"+name)
            require(info.file_size <= MiB, "oversize publisher configuration")
            raw = zm.read(info)
            require(sha(raw) == pin[field], "unexpected publisher "+name)
            return raw
        conf = published.parse_cfg(meta("cfg_args", "cfg_sha256").decode())
        require(all(conf[k] == v for k,v in pin["cfg"].items()), "configuration differs")
        cameras = json.loads(meta("cameras.json", "camera_sha256"))
        names = [c["img_name"] for c in cameras]
        pattern = re.compile(scene+r"/(?:"+conf["images"]+r"/[a-zA-Z0-9_-]+\.JPG|sparse/0/(?:images|cameras|points3D)\.bin)")
        selected = [i for i in zd.infolist() if pattern.fullmatch(i.filename)]
        rows = sorted([i.filename, i.file_size, f"{i.CRC:08x}"] for i in selected)
        roster = sha(json.dumps(rows, separators=(",",":")).encode())
        require(roster == pin["roster_sha256"] and sum(v[1] for v in rows) == pin["data"]
                and len(rows) == pin["count"]+3, "publisher image or COLMAP roster differs")
        images = sorted(PurePosixPath(k).stem for k,_,_ in rows if k.endswith(".JPG"))
        held = images[::8]
        train = [name for i,name in enumerate(images) if i % 8]
        require(len(held) == pin["n_test"] and len(train) == pin["n_train"]
                and len(names) == len(images) == len(set(images)) == pin["count"]
                and names[:len(held)] == held and sorted(names[len(held):]) == train,
                "checkpoint split differs from sorted publisher split")
        data.permit(zd, {item.filename for item in selected})
        info = dict(scene=scene, publisher=pin, train=train, held_out=held, ply_path=key,
                    urls=[model.url,data.url], model_mtime=published.MTIME, etag=photos.ETAG)
        model.windows = []
        model.permit(zm, {key})
        with zm.open(ply) as stream:
            yield stream, info
        files = {}
        for item in sorted(selected, key=lambda x:x.header_offset):
            relative = item.filename[len(scene)+1:]
            dest = path / relative
            dest.parent.mkdir(exist_ok=True, parents=True)
            h = hashlib.sha256()
            with zd.open(item) as src, dest.open("xb") as out:
                while chunk := src.read(MiB):
                    h.update(chunk)
                    out.write(chunk)
            files[relative] = h.hexdigest()
        info.update(file_sha256=files, model_transfer=model.total, data_transfer=data.total)
