"""تحميل موديل ثري دي جاهز (obj / ply / stl / glb / gltf) وتحويله لصيغة المعاين.

مفيش أي إعادة بناء هنا: بنقرا الملف زي ما هو ونعرضه.
"""

import base64
import io
import json
import os
import struct

import numpy as np

GREY = np.array([0.62, 0.62, 0.64], np.float64)


def _col(raw):
    """ألوان من 0..255 أو 0..1 -> 0..1."""
    a = np.asarray(raw, np.float64)
    if a.size == 0:
        return a.reshape(0, 3)
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _finish(V, C, F):
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3) if F is not None and len(F) else None
    if C is None or len(C) != len(V):
        C = np.tile(GREY, (len(V), 1))
    C = _col(C).reshape(-1, 3)
    if len(C) != len(V):
        C = np.tile(GREY, (len(V), 1))
    if F is not None and len(F):
        F = F[(F >= 0).all(1) & (F < len(V)).all(1)]
    else:
        F = None
    return V, C, F


def _sample_texture(img_bytes, uv):
    """يرجّع لون لكل رأس من صورة التكستشر باستخدام إحداثيات UV."""
    from PIL import Image

    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tex = np.asarray(im, np.float64) / 255.0
    h, w, _ = tex.shape
    u = np.clip(uv[:, 0], 0, 1)
    v = np.clip(uv[:, 1], 0, 1)
    xs = np.clip((u * (w - 1)).round().astype(int), 0, w - 1)
    ys = np.clip(((1.0 - v) * (h - 1)).round().astype(int), 0, h - 1)
    return tex[ys, xs]


# ---------------------------------------------------------------- OBJ

def _parse_mtl(mtl_text):
    tex = None
    for line in mtl_text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].lower() in ("map_kd", "map_ka"):
            tex = parts[-1].replace("\\", "/").split("/")[-1]
    return tex


def load_obj(data, extra=None):
    extra = extra or {}
    text = data.decode("utf-8", "replace")
    pos, uv, nrm = [], [], []
    corners = []  # (vi, ti, ni)
    faces = []
    vcol = []
    mtl_name = None
    for line in text.splitlines():
        if not line:
            continue
        head = line[:2]
        if head == "v ":
            p = line.split()
            try:
                pos.append([float(p[1]), float(p[2]), float(p[3])])
                if len(p) >= 7:
                    vcol.append([float(p[4]), float(p[5]), float(p[6])])
                else:
                    vcol.append([np.nan, np.nan, np.nan])
            except (ValueError, IndexError):
                continue
        elif head == "vt":
            p = line.split()
            if len(p) >= 3:
                try:
                    uv.append([float(p[1]), float(p[2])])
                except ValueError:
                    uv.append([0.0, 0.0])
        elif head == "vn":
            p = line.split()
            if len(p) >= 4:
                try:
                    nrm.append([float(p[1]), float(p[2]), float(p[3])])
                except ValueError:
                    nrm.append([0.0, 0.0, 0.0])
        elif line.startswith("mtllib"):
            mtl_name = line.split(None, 1)[-1].strip()
        elif head == "f ":
            idx = []
            for tok in line.split()[1:]:
                bits = tok.split("/")
                vi = int(bits[0])
                vi = vi - 1 if vi > 0 else len(pos) + vi
                ti = ni = -1
                if len(bits) > 1 and bits[1]:
                    t = int(bits[1])
                    ti = t - 1 if t > 0 else len(uv) + t
                if len(bits) > 2 and bits[2]:
                    n = int(bits[2])
                    ni = n - 1 if n > 0 else len(nrm) + n
                idx.append((vi, ti, ni))
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])

    if not pos:
        raise ValueError("ملف OBJ مفيهوش رؤوس")

    P = np.asarray(pos, np.float64)
    VC = np.asarray(vcol, np.float64)
    has_vcol = not np.isnan(VC).all()

    # إزالة التكرار حسب (رأس، UV، نورمال) عشان التكستشر تتوزع صح
    key = {}
    order = []
    for tri in faces:
        for c in tri:
            if c not in key:
                key[c] = len(order)
                order.append(c)
    if not order:
        order = [(i, -1, -1) for i in range(len(P))]
        key = {c: i for i, c in enumerate(order)}
        faces = []

    V = P[[c[0] for c in order]]
    T = np.array([[key[c] for c in tri] for tri in faces], np.int64) if faces else None

    C = None
    if has_vcol:
        C = VC[[c[0] for c in order]]
    else:
        tex = None
        if mtl_name:
            mtl = extra.get(os.path.basename(mtl_name))
            if mtl:
                tname = _parse_mtl(mtl.decode("utf-8", "replace"))
                if tname and tname in extra:
                    tex = extra[tname]
        if tex is None:
            for name, blob in extra.items():
                if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".tga", ".bmp")):
                    tex = blob
                    break
        if tex is not None and uv:
            UV = np.asarray(uv, np.float64)
            vt = np.array([c[1] for c in order])
            ok = vt >= 0
            if ok.any():
                UVs = np.zeros((len(order), 2))
                UVs[ok] = UV[vt[ok]]
                try:
                    C = _sample_texture(tex, UVs)
                except Exception:
                    C = None
    return _finish(V, C, T)


# ---------------------------------------------------------------- PLY

def load_ply(data):
    end = data.find(b"end_header")
    if end < 0:
        raise ValueError("ملف PLY مش سليم")
    end += len(b"end_header")
    while end < len(data) and data[end:end + 1] in (b"\r", b"\n"):
        end += 1
    header = data[:end].decode("ascii", "replace")
    body = data[end:]
    fmt = "ascii"
    nvert = 0
    nface = 0
    props = []
    in_vert = False
    for line in header.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            in_vert = p[1] == "vertex"
            if p[1] == "vertex":
                nvert = int(p[2])
            elif p[1] == "face":
                nface = int(p[2])
        elif p[0] == "property" and in_vert:
            props.append((p[-1], p[1]))

    if fmt == "ascii":
        lines = body.decode("ascii", "replace").splitlines()
        rows = []
        for i in range(min(nvert, len(lines))):
            rows.append([float(x) for x in lines[i].split()])
        arr = np.asarray(rows, np.float64)
        names = [n for n, _ in props]
        col = {n: i for i, n in enumerate(names)}
        V = arr[:, [col["x"], col["y"], col["z"]]]
        C = None
        if all(k in col for k in ("red", "green", "blue")):
            C = arr[:, [col["red"], col["green"], col["blue"]]]
        F = None
        if nface and len(lines) > nvert:
            fl = []
            for i in range(nvert, min(nvert + nface, len(lines))):
                p = lines[i].split()
                if len(p) >= 4:
                    idx = [int(x) for x in p[1:1 + int(p[0])]]
                    for k in range(1, len(idx) - 1):
                        fl.append([idx[0], idx[k], idx[k + 1]])
            F = np.asarray(fl, np.int64) if fl else None
        return _finish(V, C, F)

    endian = "<" if "little" in fmt else ">"
    types = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
             "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
             "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
             "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}
    dt = np.dtype([(n, endian + types.get(t, "f4")) for n, t in props])
    vbytes = dt.itemsize * nvert
    varr = np.frombuffer(body[:vbytes], dtype=dt)
    V = np.stack([varr["x"], varr["y"], varr["z"]], 1).astype(np.float64)
    names = [n for n, _ in props]
    C = None
    if all(k in names for k in ("red", "green", "blue")):
        C = np.stack([varr["red"], varr["green"], varr["blue"]], 1).astype(np.float64)
    F = None
    rest = body[vbytes:]
    if nface and len(rest) > 1:
        faces = []
        off = 0
        list_dt = np.dtype([("n", "u1"), ("i", endian + "i4", (3,))])
        for _ in range(nface):
            if off + list_dt.itemsize > len(rest):
                break
            rec = np.frombuffer(rest[off:off + list_dt.itemsize], dtype=list_dt)[0]
            faces.append(list(rec["i"]))
            off += list_dt.itemsize
        if faces:
            F = np.asarray(faces, np.int64)
    return _finish(V, C, F)


# ---------------------------------------------------------------- STL

def load_stl(data):
    if data[:5] == b"solid" and b"facet" in data[:400]:
        text = data.decode("ascii", "replace")
        tri = []
        cur = []
        for line in text.splitlines():
            p = line.split()
            if not p:
                continue
            if p[0] == "vertex" and len(p) >= 4:
                cur.append([float(p[1]), float(p[2]), float(p[3])])
                if len(cur) == 3:
                    tri.append(cur)
                    cur = []
        T3 = np.asarray(tri, np.float64)
    else:
        n = struct.unpack("<I", data[80:84])[0]
        rec = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
        arr = np.frombuffer(data[84:84 + rec.itemsize * n], dtype=rec)
        T3 = arr["v"].astype(np.float64)
    if len(T3) == 0:
        raise ValueError("ملف STL مفيهوش مثلثات")
    flat = T3.reshape(-1, 3)
    key = np.round(flat, 6)
    _, idx = np.unique(key, axis=0, return_inverse=True)
    V = flat
    F = idx.reshape(-1, 3)
    return _finish(V, None, F)


# ---------------------------------------------------------------- glTF

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
         5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _buffer_bytes(gltf, idx, glb_bin, extra):
    buf = gltf["buffers"][idx]
    uri = buf.get("uri")
    if uri is None:
        return glb_bin or b""
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    name = uri.replace("\\", "/").split("/")[-1]
    if name in extra:
        return extra[name]
    raise ValueError("ملف %s مطلوب جنب الـ gltf" % name)


def _accessor(gltf, ai, glb_bin, extra):
    acc = gltf["accessors"][ai]
    n = acc["count"]
    ncomp = _NCOMP.get(acc["type"], 1)
    dt = np.dtype(_COMP.get(acc["componentType"], np.float32))
    if "bufferView" not in acc:
        return np.zeros((n, ncomp), dt)
    bv = gltf["bufferViews"][acc["bufferView"]]
    blob = _buffer_bytes(gltf, bv["buffer"], glb_bin, extra)
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or (dt.itemsize * ncomp)
    if stride == dt.itemsize * ncomp:
        arr = np.frombuffer(blob, dtype=dt, count=n * ncomp, offset=start)
        return arr.reshape(n, ncomp)
    out = np.zeros((n, ncomp), dt)
    for i in range(n):
        out[i] = np.frombuffer(blob, dtype=dt, count=ncomp, offset=start + i * stride)
    return out


def _node_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T
    M = np.eye(4)
    t = node.get("translation")
    r = node.get("rotation")
    s = node.get("scale")
    T = np.eye(4)
    if t:
        T[:3, 3] = t
    R = np.eye(4)
    if r:
        x, y, z, w = r
        R[:3, :3] = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    S = np.eye(4)
    if s:
        S[0, 0], S[1, 1], S[2, 2] = s
    return T @ R @ S


def load_gltf(data, extra=None, glb_bin=None):
    extra = extra or {}
    if glb_bin is None:
        gltf = json.loads(data.decode("utf-8", "replace"))
    else:
        gltf = data
    Vs, Cs, Fs = [], [], []
    off = 0
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    roots = scenes[gltf.get("scene", 0)]["nodes"] if scenes else list(range(len(nodes)))

    def walk(ni, parent):
        node = nodes[ni]
        M = parent @ _node_matrix(node)
        if "mesh" in node:
            add_mesh(gltf["meshes"][node["mesh"]], M)
        for c in node.get("children", []):
            walk(c, M)

    def add_mesh(mesh, M):
        nonlocal off
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            V = np.asarray(_accessor(gltf, attrs["POSITION"], glb_bin, extra), np.float64)
            if V.ndim == 1:
                V = V.reshape(-1, 3)
            V = V @ M[:3, :3].T + M[:3, 3]
            C = None
            if "COLOR_0" in attrs:
                C = np.asarray(_accessor(gltf, attrs["COLOR_0"], glb_bin, extra), np.float64)
                C = C.reshape(len(V), -1)[:, :3]
            if C is None:
                C = _tex_color(gltf, prim, attrs, len(V), glb_bin, extra)
            if "indices" in prim:
                I = np.asarray(_accessor(gltf, prim["indices"], glb_bin, extra)).reshape(-1).astype(np.int64)
                if len(I) % 3:
                    I = I[:len(I) - len(I) % 3]
                F = I.reshape(-1, 3) + off
            else:
                F = (np.arange(len(V)) // 3 * 3).reshape(-1, 3) + off if len(V) % 3 == 0 else None
            Vs.append(V)
            # Keep one color row per vertex for every primitive. Concatenating
            # a mix of textured/colorized primitives and uncolored primitives
            # previously crashed because NumPy cannot concatenate None values.
            Cs.append(C if C is not None else np.tile(GREY, (len(V), 1)))
            if F is not None:
                Fs.append(F)
            off += len(V)

    for r in roots:
        walk(r, np.eye(4))
    if not Vs:
        raise ValueError("ملف glTF مفيهوش هندسة")
    V = np.concatenate(Vs, 0)
    C = np.concatenate(Cs, 0)
    F = np.concatenate(Fs, 0) if Fs else None
    return _finish(V, C, F)


def _tex_color(gltf, prim, attrs, nvert, glb_bin, extra):
    try:
        mat = gltf.get("materials", [])[prim["material"]]
        pbr = mat.get("pbrMetallicRoughness", {})
        tex = pbr.get("baseColorTexture")
        if tex is None or "TEXCOORD_0" not in attrs:
            return None
        src = gltf["textures"][tex["index"]].get("source")
        if src is None:
            return None
        img = gltf["images"][src]
        if "bufferView" in img:
            bv = gltf["bufferViews"][img["bufferView"]]
            blob = _buffer_bytes(gltf, bv["buffer"], glb_bin, extra)
            start = bv.get("byteOffset", 0)
            blob = blob[start:start + bv["byteLength"]]
        else:
            name = img.get("uri", "").replace("\\", "/").split("/")[-1]
            blob = extra.get(name)
        if not blob:
            return None
        UV = np.asarray(_accessor(gltf, attrs["TEXCOORD_0"], glb_bin, extra), np.float64).reshape(nvert, -1)[:, :2]
        col = _sample_texture(blob, UV)
        tint = np.asarray(pbr.get("baseColorFactor", [1, 1, 1, 1]), np.float64)[:3]
        return col * tint
    except Exception:
        return None


def load_glb(data, extra=None):
    if data[:4] != b"glTF":
        raise ValueError("ملف GLB مش سليم")
    off = 12
    js = None
    binchunk = None
    while off + 8 <= len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8:off + 8 + clen]
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8", "replace"))
        elif ctype == 0x004E4942:
            binchunk = chunk
        off += 8 + clen + ((4 - clen % 4) % 4 if clen % 4 else 0)
    if js is None:
        raise ValueError("ملف GLB مفيهوش JSON")
    return load_gltf(js, extra=extra, glb_bin=binchunk)


# ---------------------------------------------------------------- واجهة

LOADERS = {".obj": load_obj, ".ply": load_ply, ".stl": load_stl}


def load_model(name, data, extra=None):
    ext = os.path.splitext(name)[1].lower()
    if ext == ".glb":
        return load_glb(data, extra)
    if ext == ".gltf":
        return load_gltf(data, extra)
    fn = LOADERS.get(ext)
    if fn is None:
        raise ValueError("الصيغة %s مش مدعومة" % ext)
    return fn(data, extra) if ext == ".obj" else fn(data)


def viewer_bytes(V, C, F, max_faces=200000):
    """نفس صيغة viewer.bin: int32 ver, nv, nt ثم رؤوس/نورمال/ألوان/مثلثات."""
    V = np.asarray(V, np.float32)
    C = np.clip(np.asarray(C, np.float32), 0, 1)
    F = np.asarray(F, np.int32) if F is not None and len(F) else np.zeros((0, 3), np.int32)
    if len(F) > max_faces:
        sel = np.random.default_rng(0).choice(len(F), max_faces, replace=False)
        F = F[sel]
        used = np.unique(F)
        remap = -np.ones(len(V), np.int64)
        remap[used] = np.arange(len(used))
        V, C, F = V[used], C[used], remap[F].astype(np.int32)
    N = _normals(V, F)
    c0 = np.median(V, 0)
    r = float(np.percentile(np.linalg.norm(V - c0, axis=1), 99)) + 1e-9
    V = ((V - c0) / r).astype(np.float32)
    col8 = np.clip(C * 255, 0, 255).astype(np.uint8)
    pad = (-len(col8) * 3) % 4
    out = bytearray()
    out += np.array([2, len(V), len(F)], np.int32).tobytes()
    out += V.tobytes()
    out += N.astype(np.float32).tobytes()
    out += col8.tobytes()
    if pad:
        out += b"\0" * pad
    if len(F):
        out += F.tobytes()
    return bytes(out), len(V), len(F)


def _normals(V, F):
    if F is None or len(F) == 0:
        return np.tile(np.array([0.0, 0.0, 1.0], np.float32), (len(V), 1))
    a = V[F[:, 0]]
    b = V[F[:, 1]]
    c = V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.maximum(ln, 1e-12)
    N[~np.isfinite(N)] = 0
    return N
