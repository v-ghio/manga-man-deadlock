"""Geometry of the Pinocchio gun (option 3, "Nariz de mentiroso"): a long wooden nose for Kelvin's gun.

Kelvin's own gun mesh is left as it is. New pieces are added to it:
  - a long nose that comes out of the muzzle, tapers and curves up a little, with a rounded tip,
  - three little twigs sprouting from the nose, each with two mango leaves,
  - two mangoes hanging under the tip on short stalks.

Everything is built in glTF metres (y up), in the bind pose of the vanilla GLB (work/uvs/kelvin_mats.glb).
build_pinocchio_gun.py writes the pieces into kelvin.vmdl_c, and build_outfit_textures.py paints their
texture patches (the same UV layout as below), so both scripts import this file.

The pieces use small, otherwise empty patches of the gun texture (2048 x 2048). The nose uses the strips of
the two rings that sit inside the barrel; the nose plugs the barrel, so those rings are never seen.
"""

from __future__ import annotations

import json
import struct

import numpy as np

# ---- shape (tuned on the concept board) -------------------------------------------------------
NOSE_START_X = -0.045  # where the nose starts, metres along the bore from the muzzle_fx bone (inside the muzzle cap)
NOSE_LENGTH = 0.72  # how far the nose reaches past its start
NOSE_BASE_R = 0.048  # radius at the base, without the flare
NOSE_FLARE = 0.014  # extra radius right at the base, so the nose looks set into the muzzle
NOSE_TIP_R = 0.016  # radius at the tip, which is closed with a rounded cap
NOSE_CURVE = 0.22  # upward bend: rise = NOSE_CURVE * distance^2 (about 11 cm at the tip)

MANGO_LENGTHS = (0.12, 0.095)  # big mango near the tip, smaller one a bit further back
MANGO_SPOTS = (0.05, 0.145)  # distance back from the nose tip where each mango hangs
MANGO_SIDE = (0.016, -0.018)  # sideways offset of each stalk
STALK_LENGTH = 0.034
STALK_RADIUS = 0.0042

# twigs: (fraction of the nose length, angle around the nose from the top in degrees (+ = right side), length)
TWIGS = ((0.30, -42.0, 0.085), (0.49, 48.0, 0.076), (0.67, -20.0, 0.064))
TWIG_RADIUS = (0.0058, 0.0022)
LEAF_LENGTH = 0.098
LEAF_WIDTH = 0.029

GLB_FROM_S2 = 0.0254  # glTF metres per Source 2 unit; axes: glb (x, y, z) = s2 (y, z, x) * 0.0254

# ---- texture patches, in pixels of the 2048 x 2048 gun texture: (x, y, width, height) -------------
TEX_SIZE = 2048
NOSE_RECT = (138, 99, 440, 50)  # along the nose -> x, around the nose -> y
MANGO_RECTS = ((652, 1951, 69, 69), (588, 933, 64, 61))  # around -> x, top to bottom -> y
LEAF_RECT = (1034, 761, 180, 47)  # along the leaf -> x, across the leaf -> y
BARK_RECT = (1222, 761, 105, 47)  # twigs and stalks: along -> x, around -> y
PATCH_RECTS = {"nose": NOSE_RECT, "mango1": MANGO_RECTS[0], "mango2": MANGO_RECTS[1], "leaf": LEAF_RECT, "bark": BARK_RECT}

# how finely each level of detail is built: (nose around, nose along, mango around, mango rings, twig sides,
# leaf rows along, leaf columns across, build twigs)
DETAIL = {
    0: (24, 44, 20, 14, 6, 8, 5, True),
    1: (16, 26, 14, 10, 5, 6, 3, True),
    2: (10, 14, 10, 7, 4, 4, 3, False),
}


def s2_to_glb(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 1], p[:, 2], p[:, 0]], 1) * GLB_FROM_S2


def glb_to_s2(p: np.ndarray, scale: bool = True) -> np.ndarray:
    q = np.stack([p[:, 2], p[:, 0], p[:, 1]], 1)
    return q / GLB_FROM_S2 if scale else q


def load_gun_glb(path: str) -> dict:
    """Gun primitive (positions, normals, uvs, triangles, per-vertex bone) and the skin's bind matrices."""
    f = open(path, "rb").read()
    jlen = struct.unpack_from("<I", f, 12)[0]
    js = json.loads(f[20 : 20 + jlen])
    binoff = 20 + jlen + 8
    ctype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def acc(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(ctype[a["componentType"]])
        n = ncomp[a["type"]]
        off = binoff + bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", dt.itemsize * n)
        raw = np.frombuffer(f, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * n, offset=off)
        arr = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], dt.itemsize * n), strides=(stride, 1))
        return arr.copy().view(dt).reshape(a["count"], n)

    for mesh in js["meshes"]:
        for prim in mesh["primitives"]:
            mat = js["materials"][prim["material"]]["name"] if "material" in prim else ""
            if "gun" not in mat.lower() and not (not mat and mesh.get("name", "").lower().endswith("gun")):
                continue
            at = prim["attributes"]
            skin = js["skins"][0]
            names = [js["nodes"][j].get("name", "") for j in skin["joints"]]
            ibm = acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)  # column-major -> row-major
            return {
                "pos": acc(at["POSITION"]).astype(np.float64),
                "nrm": acc(at["NORMAL"]).astype(np.float64),
                "uv": acc(at["TEXCOORD_0"]).astype(np.float32),
                "tris": acc(prim["indices"]).reshape(-1, 3).astype(np.int64),
                "bone": acc(at["JOINTS_0"])[:, 0].astype(np.int64),
                "bone_names": names,
                "inv_bind": ibm.astype(np.float64),
            }
    raise ValueError(f"No gun primitive in {path}")


def gun_frame(g: dict) -> tuple[np.ndarray, np.ndarray]:
    """Origin (muzzle_fx bone) and rows (bore direction, up towards the carry handle, side)."""
    names = g["bone_names"]
    bind = np.linalg.inv(g["inv_bind"][names.index("muzzle_fx")])
    origin = bind[:3, 3]
    ax = bind[:3, 0] / np.linalg.norm(bind[:3, 0])
    handle = g["pos"][g["bone"] == names.index("barrel_upper")].mean(0)
    up = handle - origin
    up -= ax * (up @ ax)
    up /= np.linalg.norm(up)
    return origin, np.stack([ax, up, np.cross(ax, up)])


# ---- nose centreline -----------------------------------------------------------------------------
def nose_radius(s: np.ndarray | float) -> np.ndarray:
    u = np.clip(np.asarray(s, dtype=np.float64) / NOSE_LENGTH, 0.0, 1.0)
    return NOSE_TIP_R + (NOSE_BASE_R - NOSE_TIP_R) * (1.0 - u) ** 1.15 + NOSE_FLARE * np.exp(-np.asarray(s) / 0.035)


def nose_frame(s: np.ndarray | float):
    """Centre, tangent T, up-normal N and side B of the nose at distance s from its start (local gun frame)."""
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    c = np.stack([NOSE_START_X + s, NOSE_CURVE * s**2, np.zeros_like(s)], 1)
    t = np.stack([np.ones_like(s), 2 * NOSE_CURVE * s, np.zeros_like(s)], 1)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = np.stack([-t[:, 1], t[:, 0], np.zeros_like(s)], 1)
    b = np.tile([0.0, 0.0, 1.0], (len(s), 1))
    return c, t, n, b


def nose_surface(s: float, phi: float) -> tuple[np.ndarray, np.ndarray]:
    """Point and outward direction on the nose; phi is measured from the top, positive towards +side."""
    c, _, n, b = nose_frame(s)
    radial = np.cos(phi) * n[0] + np.sin(phi) * b[0]
    return c[0] + float(nose_radius(s)) * radial, radial


# ---- small mesh helpers --------------------------------------------------------------------------
class _Mesh:
    def __init__(self):
        self.pos, self.uv, self.tris, self.part, self.weld = [], [], [], [], []
        self.n = 0

    def add(self, pos, uv, tris, part, weld=None):
        pos = np.asarray(pos, np.float64).reshape(-1, 3)
        k = len(pos)
        self.pos.append(pos)
        self.uv.append(np.asarray(uv, np.float64).reshape(-1, 2))
        self.tris.append(np.asarray(tris, np.int64).reshape(-1, 3) + self.n)
        self.part += [part] * k
        # weld groups: vertices that share a position on a UV seam get one smooth normal
        w = np.arange(k) if weld is None else np.asarray(weld)
        self.weld.append(w + self.n)
        self.n += k


def _grid_tris(rows: int, cols: int, flip: bool = False) -> np.ndarray:
    """Triangles for a (rows x cols) vertex grid, quads split along one diagonal."""
    r, c = np.meshgrid(np.arange(rows - 1), np.arange(cols - 1), indexing="ij")
    a = (r * cols + c).ravel()
    b, cc, d = a + 1, a + cols, a + cols + 1
    t = np.concatenate([np.stack([a, cc, b], 1), np.stack([b, cc, d], 1)])
    return t[:, ::-1] if flip else t


def _rect_uv(rect, fu, fv):
    x, y, w, h = rect
    return np.stack([(x + np.asarray(fu) * w) / TEX_SIZE, (y + np.asarray(fv) * h) / TEX_SIZE], -1)


def _tube(mesh, centre, radius, sides, part, rect, u_range, cap_end=True):
    """Tube along a polyline: centre (k, 3) and radius (k,), closed with a point at the end."""
    k = len(centre)
    tang = np.gradient(centre, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    ref = np.array([0.0, 1.0, 0.0]) if abs(tang[0, 1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = []
    prev = np.cross(tang[0], ref)
    prev /= np.linalg.norm(prev)
    for t in tang:  # parallel transport so the tube does not twist
        v = prev - t * (prev @ t)
        v /= np.linalg.norm(v)
        e1.append(v)
        prev = v
    e1 = np.array(e1)
    e2 = np.cross(tang, e1)
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    ring = centre[:, None, :] + radius[:, None, None] * (
        np.cos(ang)[None, :, None] * e1[:, None, :] + np.sin(ang)[None, :, None] * e2[:, None, :]
    )
    fu = np.linspace(u_range[0], u_range[1], k)
    uv = _rect_uv(rect, np.repeat(fu, sides + 1), np.tile(np.linspace(0, 1, sides + 1), k))
    weld = np.arange(k * (sides + 1)).reshape(k, sides + 1)
    weld[:, -1] = weld[:, 0]
    pos = ring.reshape(-1, 3)
    tris = _grid_tris(k, sides + 1)
    if cap_end:
        tip = centre[-1] + tang[-1] * radius[-1] * 0.8
        pos = np.vstack([pos, tip])
        uv = np.vstack([uv, _rect_uv(rect, [u_range[1]], [0.5])])
        last = (k - 1) * (sides + 1)
        ti = k * (sides + 1)
        tris = np.vstack([tris, [[last + j, last + j + 1, ti] for j in range(sides)]])
        weld = np.append(weld.ravel(), ti)
    mesh.add(pos, uv, tris, part, weld.ravel())


def _leaf(mesh, base, axis, width_dir, lift, length, width, rows, cols, droop):
    """Double-sided mango leaf: long, pointed blade folded a little along the midrib."""
    a = np.linspace(0.0, 1.0, rows + 1)
    b = np.linspace(-1.0, 1.0, cols)
    half = 0.5 * width * np.clip(np.sin(np.pi * a**0.8), 0, 1) ** 0.85
    mid = base[None, :] + np.outer(a * length, axis) + np.outer(droop * length * a**2, -lift)
    p = mid[:, None, :] + (b[None, :, None] * half[:, None, None]) * width_dir[None, None, :]
    p += (np.abs(b)[None, :, None] * half[:, None, None] * 0.28) * lift[None, None, :]
    uv = _rect_uv(LEAF_RECT, np.repeat(a, cols), np.tile((b + 1) / 2, rows + 1))
    pos = p.reshape(-1, 3)
    n = len(pos)
    tris = _grid_tris(rows + 1, cols)
    # the blade comes to a point at both ends: those rows share one normal
    weld = np.arange(n).reshape(rows + 1, cols)
    weld[0, :] = weld[0, 0]
    weld[-1, :] = weld[-1, 0]
    # check which winding faces "lift" (up) and use it for the top side
    k = cols  # a triangle in the second row, away from the pointed base
    fn = np.cross(pos[tris[k, 1]] - pos[tris[k, 0]], pos[tris[k, 2]] - pos[tris[k, 0]])
    flip_top = fn @ lift < 0
    mesh.add(pos, uv, tris[:, ::-1] if flip_top else tris, "leaf", weld.ravel())
    # under side: same shape a hair below, opposite winding, so it is seen from below too
    mesh.add(pos - lift * 0.0006, uv, tris if flip_top else tris[:, ::-1], "leaf", weld.ravel())
    return n


def _mango(mesh, top, length, flip, around, rings, rect, part):
    """Mango hanging straight down from 'top' (local frame: x forward, y up, z side)."""
    th = np.linspace(0.0, np.pi, rings + 1)[1:-1]
    ph = np.linspace(0.0, 2 * np.pi, around + 1)
    T, P = np.meshgrid(th, ph, indexing="ij")
    dx, dy, dz = np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)
    low = np.clip(-dy, 0, 1)
    w, t = 0.34 * length, 0.29 * length
    q = np.stack([dx * w * (1 - 0.18 * low**2), dy * 0.5 * length, dz * t * (1 - 0.12 * low**2)], -1)
    q[..., 0] += flip * (0.09 * length * dy**2 + 0.07 * length * low**3)  # kidney bend and little beak
    q[..., 1] -= 0.05 * length * np.clip(dy, 0, 1) ** 6  # slightly flat shoulder at the stalk
    centre = top - np.array([0.0, 0.5 * length * 0.97, 0.0])
    ring = centre + q
    top_pt = centre + np.array([0.0, 0.5 * length * 0.95, 0.0])
    bot_pt = centre + np.array([flip * 0.16 * length, -0.5 * length, 0.0])
    pos = np.vstack([top_pt, ring.reshape(-1, 3), bot_pt])
    fu = (P / (2 * np.pi)).ravel()
    fv = (T / np.pi).ravel()
    uv = np.vstack([_rect_uv(rect, [0.5], [0.0]), _rect_uv(rect, fu, fv), _rect_uv(rect, [0.5], [1.0])])
    nr, nc = len(th), around + 1
    body = _grid_tris(nr, nc) + 1
    top_fan = [[0, 1 + j + 1, 1 + j] for j in range(around)]
    last = 1 + (nr - 1) * nc
    bi = 1 + nr * nc
    bot_fan = [[bi, last + j, last + j + 1] for j in range(around)]
    tris = np.vstack([top_fan, body, bot_fan])
    weld = np.arange(len(pos))
    w2 = weld[1:-1].reshape(nr, nc)
    w2[:, -1] = w2[:, 0]
    # outward winding check (first body triangle should face away from the centre)
    a, b, c = pos[tris[around]]
    if np.cross(b - a, c - a) @ (a - centre) < 0:
        tris = tris[:, ::-1]
    mesh.add(pos, uv, tris, part, weld)


def _nose(mesh, around, along):
    """Nose tube from inside the muzzle cap to a rounded tip."""
    sv = NOSE_LENGTH * (1 - np.cos(np.linspace(0, np.pi / 2, along)) ** 1.0)  # finer near the base
    sv = np.unique(np.concatenate([np.linspace(0, 0.08, 6), sv]))
    cap = np.linspace(0, np.pi / 2, 6)[1:]
    c, t, n, b = nose_frame(sv)
    r = nose_radius(sv)
    ph = np.pi + np.linspace(0, 2 * np.pi, around + 1)  # start and end at the bottom: the seam is underneath
    rad = np.cos(ph)[None, :, None] * n[:, None, :] + np.sin(ph)[None, :, None] * b[:, None, :]
    rings = c[:, None, :] + r[:, None, None] * rad
    # rounded tip
    ct, tt, nt, bt = nose_frame(NOSE_LENGTH)
    rt = float(nose_radius(NOSE_LENGTH))
    radt = np.cos(ph)[:, None] * nt[0] + np.sin(ph)[:, None] * bt[0]
    cap_rings = np.array([ct[0] + tt[0] * rt * np.sin(a) + rt * np.cos(a) * radt for a in cap[:-1]])
    rings = np.concatenate([rings, cap_rings], 0)
    tip = ct[0] + tt[0] * rt
    arc = np.concatenate([sv, NOSE_LENGTH + rt * cap[:-1]])
    fu = arc / (NOSE_LENGTH + rt)
    k = len(rings)
    uv = _rect_uv(NOSE_RECT, np.repeat(fu, around + 1), np.tile(np.linspace(0, 1, around + 1), k))
    pos = np.vstack([rings.reshape(-1, 3), tip])
    uv = np.vstack([uv, _rect_uv(NOSE_RECT, [1.0], [0.5])])
    tris = _grid_tris(k, around + 1)
    last = (k - 1) * (around + 1)
    ti = k * (around + 1)
    tris = np.vstack([tris, [[last + j, last + j + 1, ti] for j in range(around)]])
    a, bb, cc = pos[tris[0]]
    if np.cross(bb - a, cc - a) @ (a - c[0]) < 0:
        tris = tris[:, ::-1]
    weld = np.arange(len(pos))
    w2 = weld[:-1].reshape(k, around + 1)
    w2[:, -1] = w2[:, 0]
    mesh.add(pos, uv, tris, "nose", weld)


def _twig(mesh, s, phi, length, sides, leaf_rows, leaf_cols, seed):
    rng = np.random.default_rng(seed)
    base, radial = nose_surface(s, phi)
    _, t, _, _ = nose_frame(s)
    t = t[0]
    d0 = 0.78 * radial + 0.55 * t + 0.12 * np.array([0.0, 1.0, 0.0])
    d0 /= np.linalg.norm(d0)
    k = 6
    tt = np.linspace(0, 1, k)
    bend = t - d0 * (t @ d0)
    centre = base - radial * 0.004 + np.outer(tt * length, d0) + np.outer(0.18 * length * tt**2, bend)
    radius = TWIG_RADIUS[0] + (TWIG_RADIUS[1] - TWIG_RADIUS[0]) * tt
    _tube(mesh, centre, radius, sides, "twig", BARK_RECT, (0.0, 0.55))
    if leaf_rows <= 0:
        return
    side = np.cross(d0, t)
    side /= np.linalg.norm(side) + 1e-12
    for j, (at, turn) in enumerate(((0.62, 1.0), (1.0, -1.0))):
        i = min(int(round(at * (k - 1))), k - 1)
        p0 = centre[i]
        axis = d0 * 0.55 + turn * side * 0.75 + t * 0.35 + rng.normal(0, 0.06, 3)
        axis /= np.linalg.norm(axis)
        up = np.array([0.0, 1.0, 0.0]) * 0.6 + radial * 0.4
        wdir = np.cross(up, axis)
        wdir /= np.linalg.norm(wdir)
        lift = np.cross(axis, wdir)
        lift /= np.linalg.norm(lift)
        scale = 1.0 - 0.12 * j
        _leaf(mesh, p0, axis, wdir, lift, LEAF_LENGTH * scale, LEAF_WIDTH * scale, leaf_rows, leaf_cols, droop=0.22)


def _stalk_and_mango(mesh, idx, around, rings, sides):
    s = NOSE_LENGTH - MANGO_SPOTS[idx]
    z = MANGO_SIDE[idx]
    c, _, n, _ = nose_frame(s)
    # point on the underside of the nose, nudged sideways
    phi = np.pi - np.arcsin(np.clip(z / float(nose_radius(s)), -0.9, 0.9))
    attach, radial = nose_surface(s, phi)
    attach = attach - radial * 0.004
    tt = np.linspace(0, 1, 4)
    sway = np.array([0.006, 0.0, 0.0]) * (1 if idx == 0 else -1)
    centre = attach + np.outer(tt, [0.0, -STALK_LENGTH, 0.0]) + np.outer(tt**2, sway)
    radius = STALK_RADIUS * (1 - 0.25 * tt)
    _tube(mesh, centre, radius, sides, "stalk", BARK_RECT, (0.6, 1.0), cap_end=False)
    top = centre[-1] + np.array([0.0, 0.005, 0.0])
    _mango(mesh, top, MANGO_LENGTHS[idx], 1.0 if idx == 0 else -1.0, around, rings, MANGO_RECTS[idx], f"mango{idx + 1}")
    return attach, top


def _smooth_normals(pos, tris, weld):
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    acc = np.zeros((int(weld.max()) + 1, 3))
    for k in range(3):
        np.add.at(acc, weld[tris[:, k]], fn)
    vn = acc[weld]
    ln = np.linalg.norm(vn, axis=1)
    bad = ln < 1e-12
    if bad.any():  # vertices that only touch zero-area triangles borrow from their neighbours
        unit = vn / np.maximum(ln, 1e-12)[:, None]
        nb = np.zeros_like(vn)
        for k in range(3):
            for j in range(3):
                if j != k:
                    np.add.at(nb, tris[:, k], unit[tris[:, j]])
        vn[bad] = nb[bad]
        ln = np.linalg.norm(vn, axis=1)
    return vn / (ln[:, None] + 1e-12)


def _tangents(pos, uv, tris, nrm):
    """Per-vertex tangent (direction of +u) and glTF-style handedness w."""
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    w0, w1, w2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = w1 - w0, w2 - w0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-14, 1e-14, r)
    sdir = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    tdir = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    ts = np.zeros_like(pos)
    bs = np.zeros_like(pos)
    for k in range(3):
        np.add.at(ts, tris[:, k], sdir)
        np.add.at(bs, tris[:, k], tdir)
    t = ts - nrm * (ts * nrm).sum(1, keepdims=True)
    bad = np.linalg.norm(t, axis=1) < 1e-12
    alt = np.cross(nrm, np.where(np.abs(nrm[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
    t[bad] = alt[bad]
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    w = np.where((np.cross(nrm, t) * bs).sum(1) < 0, -1.0, 1.0)
    return t, w


def build_parts(g: dict, lod: int = 0) -> dict:
    """New pieces for one level of detail, in glTF metres (bind pose)."""
    around, along, m_around, m_rings, sides, leaf_rows, leaf_cols, with_twigs = DETAIL[lod]
    mesh = _Mesh()
    _nose(mesh, around, along)
    twigs = []
    if with_twigs:
        for i, (frac, deg, ln) in enumerate(TWIGS):
            _twig(mesh, frac * NOSE_LENGTH, np.radians(deg), ln, sides, leaf_rows, leaf_cols, seed=11 + i)
            twigs.append((frac * NOSE_LENGTH, np.radians(deg), ln))
    hangs = [_stalk_and_mango(mesh, i, m_around, m_rings, max(sides, 5)) for i in range(2)]
    loc = np.vstack(mesh.pos)
    uv = np.vstack(mesh.uv)
    tris = np.vstack(mesh.tris)
    weld = np.concatenate(mesh.weld)
    _, weld = np.unique(weld, return_inverse=True)
    nrm_l = _smooth_normals(loc, tris, weld.ravel())
    origin, rot = gun_frame(g)
    pos = origin + loc @ rot
    nrm = nrm_l @ rot
    tan, tw = _tangents(pos, uv, tris, nrm)
    ct, _, _, _ = nose_frame(NOSE_LENGTH)
    tip_local = ct[0] + np.array([float(nose_radius(NOSE_LENGTH)), 0.0, 0.0])
    return {
        "pos": pos,
        "nrm": nrm,
        "tan": tan,
        "tan_w": tw,
        "uv": uv.astype(np.float64),
        "tris": tris,
        "part": np.array(mesh.part),
        "local": loc,
        "origin": origin,
        "rot": rot,
        "tip": origin + tip_local @ rot,
        "mangoes": [(origin + a @ rot, origin + tp @ rot, MANGO_LENGTHS[i]) for i, (a, tp) in enumerate(hangs)],
        "twigs": twigs,
    }
