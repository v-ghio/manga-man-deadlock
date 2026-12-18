"""Geometry of the giant mango backpack (option M1, "manga deitada"): the log and everything on Kelvin's back
(log, pot, roll, ropes, straps, buckles, pendants) is replaced by one big mango lying across the back.

The pieces:
  - the mango, its stalk end at the character's left shoulder (world +x) and its belly up,
  - a thick woody stalk at that end with three big mango leaves,
  - two loops of sisal rope around the fruit.

Everything is built in glTF metres (y up), in the bind pose of the vanilla GLB (work/uvs/kelvin_mats.glb), like
pinocchio_geom.py. build_mango_pack.py writes the pieces into kelvin.vmdl_c in place of the old backpack, and
build_outfit_textures.py paints the texture (mango_pack_paint.py) with the same UV layout as below, so both scripts
import this file.

The whole backpack texture (2048 x 2048) is free, as none of the old backpack is left, so the pieces get roomy
patches of it: the mango skin takes the top two thirds.
"""

from __future__ import annotations

import math

import numpy as np

# ---- shape (tuned on Option A diagonal + camera-facing 7K sticker) ----------------------------------
FRUIT_TOP = (0.40, 2.20, -0.52)  # stalk end of the mango, glTF metres (back view: +x is screen left)
FRUIT_HANG = (-0.75, -0.66, 0.04)  # diagonal across the back (upper-left shoulder toward lower-right waist)
FRUIT_BELLY = (0.40, 0.90, -0.15)  # the rounder side of the mango faces up/left
FRUIT_LENGTH = 1.16
FRUIT_PLUMP = 0.80  # thickness relative to a normal mango's proportions
FRUIT_FLAT = 0.84  # front to back squash, so it sits close to the back
STICKER_VIEW = (-0.88, 0.14, -0.45)  # angled toward the right-behind third-person combat-idle camera
BAND_SPOTS = (0.3, 0.7)  # where the two rope loops go, as a fraction of the length from the stalk end
BAND_RADIUS = 0.016
BAND_OFFSET = 0.016  # rope centre distance from the skin (plus a bit, so it presses in rather than floats)
STALK_LENGTH = 0.16
STALK_RADII = (0.034, 0.024)
STALK_OUT = (0.45, 0.50, -0.25)  # where the stalk and the leaves lean (outwards, up and back)
LEAF_LENGTH = 0.5
LEAF_SEED = 1

GLB_FROM_S2 = 0.0254  # glTF metres per Source 2 unit; axes: glb (x, y, z) = s2 (y, z, x) * 0.0254

# ---- texture patches, in pixels of the 2048 x 2048 backpack texture: (x, y, width, height) ------------
TEX_SIZE = 2048
PAD = 8  # painted margin around every patch, so mip maps do not pull in the neighbours
SKIN_RECT = (16, 16, 2016, 1392)  # around the fruit -> x, stalk (top) to tip (bottom) -> y
ROPE_RECT = (16, 1432, 2016, 48)  # along the rope -> x, around -> y
LEAF_RECTS = ((16, 1512, 1000, 240), (16, 1784, 1000, 240))  # along the leaf -> x, across -> y (fresh, old)
STALK_RECT = (1048, 1512, 240, 240)  # around -> x, along (fruit end at the top) -> y
CAP_RECT = (1320, 1512, 96, 96)  # the cut end of the stalk: a disc
PATCH_RECTS = {"skin": SKIN_RECT, "rope": ROPE_RECT, "leaf0": LEAF_RECTS[0], "leaf1": LEAF_RECTS[1], "stalk": STALK_RECT,
               "cap": CAP_RECT}

# how finely each level of detail is built: fruit rings along, fruit sides around, rope points per loop,
# rope sides, stalk sides, stalk points per span, leaf rows along, leaf columns across
DETAIL = {
    0: dict(rings=56, sides=72, rope_n=96, rope_sides=10, stalk_sides=12, stalk_n=6, leaf_rows=16, leaf_cols=7),
    1: dict(rings=40, sides=48, rope_n=64, rope_sides=7, stalk_sides=8, stalk_n=4, leaf_rows=10, leaf_cols=5),
    2: dict(rings=22, sides=28, rope_n=36, rope_sides=5, stalk_sides=6, stalk_n=3, leaf_rows=6, leaf_cols=3),
}

UP = np.array([0.0, 1.0, 0.0])


def glb_to_s2(p: np.ndarray, scale: bool = True) -> np.ndarray:
    q = np.stack([p[:, 2], p[:, 0], p[:, 1]], 1)
    return q / GLB_FROM_S2 if scale else q


def s2_to_glb(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, 1], p[:, 2], p[:, 0]], 1) * GLB_FROM_S2


def _n(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _ss(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ---- the fruit ------------------------------------------------------------------------------------------
class Fruit:
    """A mango surface: stalk end at `top`, lying along `hang`, the rounder side (belly) toward `belly`.
    s in 0..1 along (0 = stalk end), ph around (0 = belly, pi/2 = +c with c = a x b)."""

    def __init__(self, top=FRUIT_TOP, hang=FRUIT_HANG, belly=FRUIT_BELLY, length=FRUIT_LENGTH, plump=FRUIT_PLUMP,
                 flat=FRUIT_FLAT):
        self.top = np.asarray(top, np.float64)
        self.a = _n(hang)
        belly = np.asarray(belly, np.float64)
        self.b = _n(belly - self.a * np.dot(belly, self.a))
        self.c = np.cross(self.a, self.b)
        self.L, self.plump, self.flat = length, plump, flat

    def R(self, s):
        return 0.5 * 0.64 * self.L * self.plump * np.sin(math.pi * np.clip(s, 0, 1) ** 0.9) ** 0.45

    def bend(self, s):
        return self.L * (0.07 * np.sin(math.pi * s) - 0.07 * _ss(0.55, 1.0, s) ** 2)

    def point(self, s, ph):
        s, ph = np.asarray(s, np.float64), np.asarray(ph, np.float64)
        R = self.R(s)
        x = s * self.L
        y = self.bend(s) + R * (1.0 + 0.12 * np.cos(ph)) * np.cos(ph)
        z = R * self.flat * np.sin(ph)
        return self.top + x[..., None] * self.a + y[..., None] * self.b + z[..., None] * self.c

    def centre(self, s):
        s = np.asarray(s, np.float64)
        return self.top + (s * self.L)[..., None] * self.a + self.bend(s)[..., None] * self.b

    def ring(self, s0, off, n):
        """A closed loop around the fruit at s0, `off` metres off the skin (first two points repeated at the end,
        so a tube along it closes)."""
        ph = np.linspace(0, 2 * math.pi, n, endpoint=False)
        P = self.point(np.full(n, s0), ph)
        d = _n(P - self.centre(s0))
        P = P + d * off
        return np.concatenate([P, P[:2]])

    def facing(self, view_dir=STICKER_VIEW, s0=0.5):
        """The ph whose surface normal faces most toward view_dir (from the fruit to the camera)."""
        ph = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        n = np.cos(ph)[:, None] * self.b + np.sin(ph)[:, None] * self.c
        return float(ph[np.argmax(n @ _n(view_dir))])

    def circumference(self, s0):
        p = self.point(np.full(361, s0), np.linspace(0, 2 * math.pi, 361))
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


# ---- mesh helpers ---------------------------------------------------------------------------------------
class _Mesh:
    def __init__(self):
        self.pos, self.nrm, self.uv, self.tris, self.part = [], [], [], [], []
        self.n = 0

    def add(self, pos, nrm, uv, tris, part):
        pos = np.asarray(pos, np.float64).reshape(-1, 3)
        tris = np.asarray(tris, np.int64)
        a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        tris = tris[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12]  # drop zero-area triangles (pointed tips)
        self.pos.append(pos)
        self.nrm.append(_n(np.asarray(nrm, np.float64).reshape(-1, 3)))
        self.uv.append(np.asarray(uv, np.float64).reshape(-1, 2))
        self.tris.append(np.asarray(tris, np.int64) + self.n)
        self.part += [part] * len(pos)
        self.n += len(pos)


def _grid_tris(rows, cols):
    T = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a, b, c, d = i * cols + j, i * cols + j + 1, (i + 1) * cols + j, (i + 1) * cols + j + 1
            T += [(a, c, b), (b, c, d)]
    return np.array(T, np.int64)


def _grid_normals(G, wrap=False):
    """Normals of a (rows, cols, 3) grid of points."""
    du = (np.roll(G, -1, 1) - np.roll(G, 1, 1)) if wrap else np.gradient(G, axis=1)
    dv = np.gradient(G, axis=0)
    return _n(np.cross(dv, du))


def _fix_winding(P, N, T):
    """Every triangle counter-clockwise seen from its vertex normals' side (the model's front faces)."""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    fn = np.cross(b - a, c - a)
    nn = N[T[:, 0]] + N[T[:, 1]] + N[T[:, 2]]
    T = T.copy()
    bad = (fn * nn).sum(1) < 0
    T[bad] = T[bad][:, [0, 2, 1]]
    return T


def _rect_uv(rect, fu, fv):
    """Texture coordinates of local (fu, fv) in 0..1 inside a patch: fu across x, fv down y (texel centres)."""
    x, y, w, h = rect
    return np.stack([(x + 0.5 + np.asarray(fu) * (w - 1)) / TEX_SIZE, (y + 0.5 + np.asarray(fv) * (h - 1)) / TEX_SIZE], -1)


def _catmull(points, n=8):
    P = np.asarray(points, np.float64)
    P = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def _tube(mesh, path, radii, sides, rect, part, along_x, closed=False):
    """Tube along a polyline with parallel-transport frames. In the patch, the tube's length runs along x
    (along_x) or along y, and its circumference along the other axis. A closed tube is a loop: the path's last
    point joins the first."""
    path = np.asarray(path, np.float64)
    if closed:
        tng = _n(np.roll(path, -1, 0) - np.roll(path, 1, 0))
        path = np.concatenate([path, path[:1]])
        tng = np.concatenate([tng, tng[:1]])
    else:
        tng = _n(np.gradient(path, axis=0))
    radii = np.broadcast_to(np.asarray(radii, np.float64), (len(path),))
    ref = np.array([0.0, 1.0, 0.0]) if abs(tng[0][1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ns = [_n(np.cross(tng[0], ref))]
    for i in range(1, len(path)):
        ns.append(_n(ns[-1] - tng[i] * np.dot(ns[-1], tng[i])))
    if closed:
        ns[-1] = ns[0]
    ns = np.array(ns)
    bs = np.cross(tng, ns)
    ph = np.linspace(0, 2 * math.pi, sides + 1)
    seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    along = seg / seg[-1]
    d = np.cos(ph)[None, :, None] * ns[:, None, :] + np.sin(ph)[None, :, None] * bs[:, None, :]
    P = path[:, None, :] + radii[:, None, None] * d
    around = np.broadcast_to(ph[None, :] / (2 * math.pi), (len(path), sides + 1))
    al = np.broadcast_to(along[:, None], (len(path), sides + 1))
    UV = _rect_uv(rect, al, around) if along_x else _rect_uv(rect, around, al)
    P, N = P.reshape(-1, 3), d.reshape(-1, 3)
    T = _fix_winding(P, N, _grid_tris(len(path), sides + 1))
    mesh.add(P, N, UV.reshape(-1, 2), T, part)
    return path, tng, ns, bs


def _cap(mesh, centre, normal, ns, bs, radius, sides, rect, part):
    """A flat disc closing a tube end, facing `normal`; its texture is the disc inscribed in the patch."""
    ph = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    ring = centre + radius * (np.cos(ph)[:, None] * ns + np.sin(ph)[:, None] * bs)
    P = np.vstack([centre[None], ring])
    N = np.broadcast_to(_n(normal), P.shape)
    fu = np.concatenate([[0.5], 0.5 + 0.5 * np.cos(ph)])
    fv = np.concatenate([[0.5], 0.5 + 0.5 * np.sin(ph)])
    T = np.array([(0, 1 + k, 1 + (k + 1) % sides) for k in range(sides)], np.int64)
    T = _fix_winding(P, N, T)
    mesh.add(P, N, _rect_uv(rect, fu, fv), T, part)


def _leaf(mesh, base, direction, up, length, width, rect, part, rows, cols, droop=0.75, fold=0.2):
    """A mango leaf (long, pointed), from `base` along `direction`, its upper face toward `up`; droop bends it down
    along its length, fold lifts the edges (V section). Two-sided: the back face is its own copy."""
    d0 = _n(direction)
    upv = _n(np.asarray(up, np.float64) - d0 * np.dot(up, d0))
    side = np.cross(d0, upv)
    s = np.linspace(0, 1, rows)
    ang = droop * s ** 1.4
    dirs = np.cos(ang)[:, None] * d0 - np.sin(ang)[:, None] * upv
    ups = np.sin(ang)[:, None] * d0 + np.cos(ang)[:, None] * upv
    step = length / (rows - 1)
    mid = base + np.concatenate([[np.zeros(3)], np.cumsum(dirs[:-1] * step, axis=0)])
    w = width * 0.5 * np.sin(math.pi * np.clip(s, 0, 1) ** 0.72) ** 0.9
    w[0] = width * 0.04
    cc = np.linspace(-1, 1, cols)
    P = (mid[:, None, :] + (cc[None, :, None] * w[:, None, None]) * side[None, None, :]
         + (fold * np.abs(cc)[None, :, None] * w[:, None, None]) * ups[:, None, :])
    G = P
    P = P.reshape(-1, 3)
    UV = _rect_uv(rect, np.broadcast_to(s[:, None], (rows, cols)), np.broadcast_to((cc[None, :] + 1) / 2, (rows, cols)))
    UV = UV.reshape(-1, 2)
    Ng = _grid_normals(G)
    for r in range(1, rows):  # the pointed tip row is a single point: it takes the normals of the row before
        flat = np.linalg.norm(Ng[r], axis=1) < 0.5
        Ng[r][flat] = Ng[r - 1][flat]
    Nup = Ng.reshape(-1, 3)
    if np.dot(Nup.reshape(rows, cols, 3)[rows // 2, cols // 2], ups[rows // 2]) < 0:
        Nup = -Nup
    T = _fix_winding(P, Nup, _grid_tris(rows, cols))
    mesh.add(P, Nup, UV, T, part)
    mesh.add(P, -Nup, UV, T[:, [0, 2, 1]], part)


# ---- the pieces -----------------------------------------------------------------------------------------
def _fruit_mesh(mesh, fr: Fruit, rings, sides):
    s = np.linspace(0, 1, rings)[:, None]
    ph = np.linspace(0, 2 * math.pi, sides + 1)[None, :]
    G = fr.point(np.broadcast_to(s, (rings, sides + 1)), np.broadcast_to(ph, (rings, sides + 1)))
    N = _grid_normals(G[:, :sides], wrap=True)
    N = np.concatenate([N, N[:, :1]], 1)
    out = G - G[:, :-1].mean(1, keepdims=True)
    N = np.where(((N * out).sum(-1) < 0)[..., None], -N, N)
    N[0] = -fr.a
    N[-1] = _n(fr.a - 0.4 * fr.b)
    UV = _rect_uv(SKIN_RECT, np.broadcast_to(ph / (2 * math.pi), (rings, sides + 1)), np.broadcast_to(s, (rings, sides + 1)))
    P = G.reshape(-1, 3)
    N = _n(N).reshape(-1, 3)
    T = _fix_winding(P, N, _grid_tris(rings, sides + 1))  # the stalk-end and tip rings are single points
    mesh.add(P, N, UV.reshape(-1, 2), T, "skin")


def _stalk_and_leaves(mesh, fr: Fruit, det):
    rng = np.random.default_rng(LEAF_SEED)
    out_dir = np.asarray(STALK_OUT, np.float64)
    t0 = fr.top - fr.a * 0.01
    pts = _catmull([t0 + fr.a * 0.03, t0 - fr.a * STALK_LENGTH * 0.5 + UP * 0.03,
                    t0 - fr.a * STALK_LENGTH + UP * 0.08 + out_dir * 0.03], det["stalk_n"])
    radii = np.linspace(*STALK_RADII, len(pts))
    _, tng, ns, bs = _tube(mesh, pts, radii, det["stalk_sides"], STALK_RECT, "stalk", along_x=False)
    _cap(mesh, pts[-1], tng[-1], ns[-1], bs[-1], radii[-1], det["stalk_sides"], CAP_RECT, "cap")
    tip = pts[-1]
    face = _n(np.array([0.0, 0.25, -1.0]))
    dirs = [out_dir * 0.6 + UP * 0.8, out_dir * 1.0 + UP * 0.1 - face * 0.1, -out_dir * 0.4 + UP * 0.9 + face * 0.3]
    for k, d in enumerate(dirs):
        _leaf(mesh, tip - _n(d) * 0.01, _n(d), _n(face + UP * 0.3), LEAF_LENGTH * rng.uniform(0.85, 1.05), LEAF_LENGTH * 0.26,
              LEAF_RECTS[k % 2], f"leaf{k % 2}", det["leaf_rows"], det["leaf_cols"])
    return pts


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


def build_parts(lod: int = 0) -> dict:
    """The new backpack for one level of detail, in glTF metres (bind pose)."""
    det = DETAIL[lod]
    fr = Fruit()
    mesh = _Mesh()
    _fruit_mesh(mesh, fr, det["rings"], det["sides"])
    stalk = _stalk_and_leaves(mesh, fr, det)
    for s0 in BAND_SPOTS:
        loop = fr.ring(s0, BAND_OFFSET + BAND_RADIUS * 0.2, det["rope_n"])[:-2]
        _tube(mesh, loop, BAND_RADIUS, det["rope_sides"], ROPE_RECT, "rope", along_x=True, closed=True)
    pos = np.vstack(mesh.pos)
    nrm = np.vstack(mesh.nrm)
    uv = np.vstack(mesh.uv)
    tris = np.vstack(mesh.tris)
    tan, tw = _tangents(pos, uv, tris, nrm)
    return {"pos": pos, "nrm": nrm, "tan": tan, "tan_w": tw, "uv": uv, "tris": tris, "part": np.array(mesh.part),
            "fruit": fr, "stalk": stalk}


def preview_prim(material: str = "kelvin_explorer_backpack", lod: int = 0):
    """The new backpack as a preview_3d primitive (name, pos, nrm, uv, tris)."""
    p = build_parts(lod)
    return (material, p["pos"].astype(np.float32), p["nrm"].astype(np.float32), p["uv"].astype(np.float32), p["tris"])
