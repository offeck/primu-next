"""Room R2 observation audit. Pure COLMAP metadata parsing, no images or 3D points."""
import hashlib
import io
import json
import math
from pathlib import Path
import struct
from collections import Counter, defaultdict

SEED_NAMES = ("DSCF4668", "DSCF4677", "DSCF4823", "DSCF4832")
IMAGES = "92833c78b3f0ddc41e7027b573e201f2527b9945a0d693f3e866f4769d6f03c4"
ROSTER = "89c3ce72541b950054cb502e9da3c3a4b358bb3042a5e250195eff7a7f6ac000"
ELIGIBLE = "afe8f562b2154a26d71c024f7b75b3aa9bcc1ebf3d573564fc5c111662b3fe79"
EXPECTED = {
    # IDs sorted ascending and serialized as signed little-endian 64-bit integers.
    "raw_shared": (3099, "a3e345c16a3f07d7e023b2e61f24d75f046aaf560ebeb9fec14f47862093d1f5"),
    "ambiguous": (252, "194e49cf4b4bd543629fdbf59b095f183f4d0eac31f236c3a47b15a4b929defb"),
    "ambiguous_shared": (169, "e13848e199e4e6d74db4132100c54458ce1931a5c7bd1d419ecb0621bb16e0b0"),
    "outside": (17, "ae8f64f9084a306cd3eac48b4acff19219dcba1677060d0c5cb64f681accb13a"),
    "excluded": (269, "cca29122fe64b694fbca89fa59aa796ca87e2eb83b958f2dd94f606aefa31495"),
    "excluded_shared": (174, "e7627e1a8d396addbad207ac19f3d427a281f14a7686174c943f2627defbf7c1"),
    "eligible": (2925, ELIGIBLE),
}
# Number of rows, unmatched (-1), distinct matched IDs, singles, doubles, triples, off-image rows.
COUNTS = ((7854,4011,3794,3745,49,0,3), (9185,2733,6352,6253,98,1,3),
          (7514,2871,4567,4492,74,1,8), (9604,4357,5193,5139,54,0,3))
EXCLUDED_ROWS = "e3e31c27c0ae69f412907f660d576f231be4e38be58d4147baf26015073fcaf3"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def id_pin(ids):
    return sha(b"".join(struct.pack("<q", t) for t in ids))


def audit_bytes(audit):
    return (json.dumps(audit, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode("ascii")


def parse(raw):
    require(len(raw) == 42160651 and sha(raw) == IMAGES, "seed metadata bytes changed")
    reader = io.BytesIO(raw)
    require(struct.unpack("<Q", reader.read(8))[0] == 311, "wrong pose count")
    poses, tables, stats = {}, {}, {}
    for _ in range(311):
        row = struct.unpack("<i7di", reader.read(64))
        name = bytearray()
        while (ch := reader.read(1)) != b"\0":
            require(ch and len(name) < 128, "broken camera key")
            name.extend(ch)
        key = Path(name.decode()).stem
        require(key not in poses and row[-1] == 1, "ambiguous camera pose")
        poses[key] = row
        count = struct.unpack("<Q", reader.read(8))[0]
        require(24*count <= len(raw)-reader.tell(), "observation span outside metadata")
        if key not in SEED_NAMES:
            reader.seek(24*count, 1)
            continue
        table = defaultdict(list)
        missing = offscreen = 0
        for index, (x, y, t) in enumerate(struct.iter_unpack("<ddq", reader.read(24*count))):
            require(t >= -1 and math.isfinite(x) and math.isfinite(y), "bad seed point2D")
            if t == -1:
                missing += 1
                continue
            table[t].append((index, x, y))
            offscreen += int(not (0 <= x < 3114 and 0 <= y < 2075))
        freq = Counter(map(len, table.values()))
        counts = (count, missing, len(table), freq[1], freq[2], freq[3], offscreen)
        require(counts == COUNTS[SEED_NAMES.index(key)] and max(freq) == (3 if freq[3] else 2),
                "seed observation multiplicity changed")
        tables[key] = table
        stats[key] = dict(rows=count, unmatched=missing, distinct=len(table), single=freq[1],
                          double=freq[2], triple=freq[3], outside_rows=offscreen)
    require(reader.tell() == len(raw) and set(tables) == set(SEED_NAMES)
            and sha(json.dumps(sorted(poses), separators=(",", ":")).encode()) == ROSTER,
            "camera order, seeds or metadata layout changed")

    # Retain every matched point2D with the original camera and row index.
    # Reject the entire affected ID, even if a duplicate pair has identical coordinates.
    ids = sorted(set().union(*(set(d) for d in tables.values())))
    require(len(ids) == 15755, "seed track union changed")
    observations, hist, exclusions = [], Counter(), []
    shared, ambiguous, outside = set(), set(), set()
    for t in ids:
        rows, seen = [], 0
        for j, key in enumerate(SEED_NAMES):
            pts = tables[key].get(t, [])
            seen += int(bool(pts))
            if len(pts) > 1:
                ambiguous.add(t)
                hist[(len(pts), len({(x,y) for _,x,y in pts}))] += 1
            for index, x, y in pts:
                rows.append([j,index,x,y])
                if not (0 <= x < 3114 and 0 <= y < 2075):
                    outside.add(t)
        if seen > 1:
            shared.add(t)
        reasons = []
        if seen < 2:
            reasons.append("single_seed")
        if t in ambiguous:
            reasons.append("repeated_in_seed")
        if t in outside:
            reasons.append("out_of_bounds")
        observations.append([t, reasons, rows])
        if t in ambiguous or t in outside:
            exclusions.extend(struct.pack("<iqqdd", j,index,t,x,y) for j,index,x,y in rows)
    require(hist == {(2,1):57, (2,2):218, (3,2):1, (3,3):1}
            and len(exclusions) == 850 and sha(b"".join(exclusions)) == EXCLUDED_ROWS,
            "repeated or invalid observation evidence differs")
    excluded = ambiguous | outside
    eligible = sorted(shared - excluded)
    pins = {}
    groups = dict(raw_shared=shared, ambiguous=ambiguous, ambiguous_shared=ambiguous & shared,
                  outside=outside, excluded=excluded, excluded_shared=excluded & shared, eligible=eligible)
    for key, group in groups.items():
        pin = id_pin(sorted(group))
        require((len(group),pin) == EXPECTED[key], "seed roster mismatch " + key)
        pins[key] = dict(count=len(group), ids_sha256=pin)
    tracks = {key: {} for key in SEED_NAMES}
    degrees = Counter()
    for t in eligible:
        degree = 0
        for key in SEED_NAMES:
            if t in tables[key]:
                (point,) = tables[key][t]
                tracks[key][t] = point[1:]
                degree += 1
        degrees[degree] += 1
    require(degrees == {2:2155,3:616,4:154}, "seed incidence differs")
    summary = dict(schema="primu-acquisition-seed-tracks/2", images_sha256=IMAGES, roster_sha256=ROSTER,
                   seeds=list(SEED_NAMES), per_seed=stats, distinct=len(ids), groups=pins,
                   eligible_views={str(k):v for k,v in degrees.items()}, excluded_rows=len(exclusions),
                   excluded_rows_sha256=EXCLUDED_ROWS, duplicate_groups=[
                       [n,xy,hist[n,xy]] for n,xy in sorted(hist)])
    audit = dict(summary=summary, observation_columns=["seed_ordinal","point2D_idx","x","y"],
                 track_columns=["point3D_id","reasons","observations"], tracks=observations)
    return poses, tracks, audit
