"""Face B ("Bigodao") for Biris: head reshaping, skin painting, pompadour hair and a waxed handlebar mustache.

This is a library used by build_biris_face_b.py (head sculpt and textures) and build_biris_hair.py (hair and mustache
geometry). It needs no photos: everything is drawn from rules in 3D.

Coordinates are glTF metres in the bind pose, as Source2Viewer exports Kelvin: X = character's left, Y = up,
Z = forward. Source 2 inches are x_s = Z / 0.0254, y_s = X / 0.0254, z_s = Y / 0.0254. The landmarks below are for the
v1 head (vanilla head after model_biris_face_v2.sculpt_head_vertices) after base_shape().
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

EYE = np.array([0.0399, 2.2512, 0.0847])
MOUTH_Y = 2.1665
MOUTH_X = 0.034
SUBNASALE_Y = 2.190
NOSE_TIP = np.array([0.0, 2.2025, 0.139])
HAIR_C = np.array([0.0, 2.250, -0.010])  # centre used for the scalp's spherical angles

SKIN = np.array([212, 160, 132], np.float32)
SKIN_SHADE = np.array([180, 120, 96], np.float32)
BLUSH = np.array([206, 104, 94], np.float32)
FRECKLE = np.array([170, 100, 68], np.float32)
LIP = np.array([188, 96, 90], np.float32)
LIP_DARK = np.array([146, 66, 64], np.float32)
BROW = np.array([62, 40, 27], np.float32)
BROW_LIGHT = np.array([104, 70, 46], np.float32)
HAIR_DARK = np.array([40, 26, 18], np.float32)
HAIR_FADE = np.array([96, 66, 48], np.float32)
HAIR_ROUGHNESS = 0.62  # the head's skin is about 0.95; the hair and the waxed mustache get a soft sheen

# ---- face B settings --------------------------------------------------------------------------------------------
SHAPE = dict(widen=0.12, jaw=0.006, chin=0.004)
EXPRESSION = dict(brow_left=0.0095, smirk_left=0.0038)  # raised left brow, smirk on the left
BEARD = dict(top=[(0, MOUTH_Y - 0.013), (12, 2.150), (22, 2.140), (32, 2.118), (45, 2.098), (70, 2.090), (100, 2.10)],
             bottom=[2.074, 2.080, 2.090, 2.11], density=0.95, soul=True, stubble=1.0)
BEARD_COLOR = (146, 80, 42)
BEARD_DISPLACE = 0.0065
STACHE_COLOR = (140, 80, 44)
PAINT = dict(brow_raise=0.0, brow_thick=1.05, freckle_amt=0.8, beard_color=BEARD_COLOR, cheek_amt=0.55, seed=8)


def beard_profile(p: np.ndarray) -> np.ndarray:
    """Beard volume: thin stubble on the cheeks, a full pointed goatee on the chin."""
    return 0.3 + 1.0 * gauss(p[:, 0], 0, 0.018) * gauss(p[:, 1], 2.105, 0.03)


def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def gauss(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def s2_to_glb(p: np.ndarray, scale: bool = True) -> np.ndarray:
    q = np.stack([p[:, 1], p[:, 2], p[:, 0]], 1)
    return q * 0.0254 if scale else q


def glb_to_s2(p: np.ndarray, scale: bool = True) -> np.ndarray:
    q = np.stack([p[:, 2], p[:, 0], p[:, 1]], 1)
    return q / 0.0254 if scale else q


# ==== mesh helpers ================================================================================================
def vertex_normals(pos, tris):
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    n = np.zeros_like(pos)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def weld_normals(pos, tris, tol=1e-5):
    """Normals averaged over vertices that share a position (UV seams), so sculpts stay smooth."""
    key = np.round(pos / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    acc = np.zeros((inv.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, inv[tris[:, k]], fn)
    n = acc[inv]
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def uv_raster(uv, tris, attrs, res=2048):
    """Rasterize per-vertex attributes (list of [N, k] arrays) into UV space (row = v). Returns (mask, [maps])."""
    U = np.mod(uv[:, 0], 1.0) * res
    V = np.mod(uv[:, 1], 1.0) * res
    mask = np.zeros((res, res), bool)
    maps = [np.zeros((res, res, a.shape[1]), np.float64) for a in attrs]
    for t in tris:
        a, b, c = t
        xs, ys = U[t], V[t]
        x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), res - 1))
        y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), res - 1))
        if x1 < x0 or y1 < y0:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        px = np.arange(x0, x1 + 1)[None, :] + 0.5
        py = np.arange(y0, y1 + 1)[:, None] + 0.5
        w0 = ((ys[1] - ys[2]) * (px - xs[2]) + (xs[2] - xs[1]) * (py - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (px - xs[2]) + (xs[0] - xs[2]) * (py - ys[2])) / den
        w2 = 1 - w0 - w1
        ins = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not ins.any():
            continue
        sub = mask[y0:y1 + 1, x0:x1 + 1]
        sub |= ins
        for mp, at in zip(maps, attrs):
            val = w0[..., None] * at[a] + w1[..., None] * at[b] + w2[..., None] * at[c]
            s = mp[y0:y1 + 1, x0:x1 + 1]
            s[ins] = val[ins]
    return mask, maps


def dilate(img, mask, iters=12):
    """Push island colors into the gutters (avoids seams with bilinear filtering and mips)."""
    img = img.copy()
    m = mask.copy()
    for _ in range(iters):
        acc = np.zeros_like(img)
        cnt = np.zeros(m.shape)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sm = np.roll(m, (dy, dx), (0, 1))
            si = np.roll(img, (dy, dx), (0, 1))
            acc[sm] += si[sm]
            cnt[sm] += 1
        grow = (~m) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][..., None] if img.ndim == 3 else acc[grow] / cnt[grow]
        m = m | grow
    return img


def ray_mesh(orig, dirs, pos, tris, nearest=True):
    """Moller-Trumbore for many rays against all triangles: (t, hit point, triangle), nearest or farthest hit."""
    v0, v1, v2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    out_t = np.full(len(orig), np.nan)
    out_i = np.full(len(orig), -1)
    for k in range(len(orig)):
        o, d = orig[k], dirs[k]
        pv = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pv)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        tv = o - v0
        u = np.einsum("ij,ij->i", tv, pv) * inv
        qv = np.cross(tv, e1)
        v = (qv @ d) * inv
        t = np.einsum("ij,ij->i", e2, qv) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if hit.any():
            idx = np.where(hit)[0]
            j = idx[np.argmin(t[idx])] if nearest else idx[np.argmax(t[idx])]
            out_t[k] = t[j]
            out_i[k] = j
    pts = orig + dirs * out_t[:, None]
    return out_t, pts, out_i


def mesh_smooth(w, tris, iters=4):
    """Average a per-vertex value over neighbouring triangles a few times."""
    w = w.copy()
    for _ in range(iters):
        acc = np.zeros(len(w))
        cnt = np.zeros(len(w))
        for k in range(3):
            for j in range(3):
                np.add.at(acc, tris[:, k], w[tris[:, j]])
                np.add.at(cnt, tris[:, k], 1)
        w = acc / np.maximum(cnt, 1)
    return w


# ==== head shape ==================================================================================================
def base_shape(pos, prm=None):
    """Shorter lower face, wider jaw, fuller cheeks, no hair-cap ledge. Returns new positions (same order)."""
    prm = dict(dict(lift=1.0, widen=0.10, cheek=0.0035, jaw=0.004), **(prm or {}))
    p = pos.copy()
    X, Y, Z = p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy()
    aX = np.abs(X)
    # 1) vertical lift of the lower face (front heavy, fades toward the back of the jaw and the neck seam)
    ys = np.array([2.030, 2.046, 2.060, 2.075, 2.100, 2.130, 2.157, 2.180, 2.200, 2.212, 2.300])
    ds = np.array([0.000, 0.000, 0.012, 0.022, 0.024, 0.018, 0.0095, 0.0055, 0.0025, 0.000, 0.000])
    dY = np.interp(Y, ys, ds) * prm["lift"] * ss(-0.045, 0.045, Z)
    # 2) lateral widening of cheeks and jaw (keeps the eye line and the neck seam)
    dX = X * prm["widen"] * gauss(Y, 2.150, 0.055) * ss(-0.07, 0.02, Z) * ss(2.040, 2.075, Y)
    # 3) fill the hollow cheeks (under the cheekbones) and square the jaw angle
    cheek = gauss(Y, 2.196, 0.022) * gauss(aX, 0.052, 0.020) * ss(0.03, 0.075, Z)
    jaw = gauss(Y, 2.120, 0.022) * gauss(aX, 0.060, 0.018) * gauss(Z, 0.02, 0.05)
    dX += np.sign(X) * (prm["cheek"] * cheek + prm["jaw"] * jaw)
    dZ = 0.6 * prm["cheek"] * cheek
    # 4) smooth out the v1 hair-cap ledge on the upper forehead (the new hairline sits higher)
    dZ = dZ + prm.get("forehead", 0.0042) * gauss(Y, 2.316, 0.012) * gauss(X, 0.0, 0.045) * ss(0.04, 0.08, Z)
    # 5) a little more chin projection (the beard adds the rest)
    dZ = dZ + prm.get("chin", 0.003) * gauss(Y, 2.122, 0.014) * gauss(X, 0.0, 0.024) * ss(0.06, 0.09, Z)
    p[:, 0] = X + dX
    p[:, 1] = Y + dY
    p[:, 2] = Z + dZ
    # 6) remove the v1 hair-cap brim: clamp the upper forehead under a smooth, receding surface
    X, Y, Z = p[:, 0], p[:, 1], p[:, 2]
    ref = (np.abs(Y - 2.320) < 0.004) & (Z > 0.0)
    xb = np.linspace(0.0, 0.09, 19)
    zr = []
    for x0 in xb:
        sel = ref & (np.abs(np.abs(X) - x0) < 0.006)
        zr.append(Z[sel].max() if sel.any() else np.nan)
    zr = np.array(zr)
    good = np.isfinite(zr)
    if good.sum() >= 2:
        zr = np.interp(xb, xb[good], zr[good])
        z_lim = np.interp(np.abs(X), xb, zr) - 0.45 * np.maximum(Y - 2.320, 0.0)
        over = Z - z_lim
        band = ss(2.318, 2.326, Y) * ss(2.385, 2.370, Y) * ss(0.0, 0.03, Z) * ss(0.095, 0.080, np.abs(X))
        soft = 0.0015
        push = np.where(over > -soft, (over + soft) ** 2 / (4 * soft) * (over < soft) + over * (over >= soft), 0.0)
        p[:, 2] = Z - band * np.maximum(push, 0.0)
    return p


def expression(pos, brow_left=0.0, smirk_left=0.0):
    """Raised left brow (whole brow and upper lid skin) and a lifted left mouth corner."""
    p = pos.copy()
    X, Y, Z = p[:, 0], p[:, 1], p[:, 2]
    if brow_left:
        w = gauss(X, 0.040, 0.026) * gauss(Y, 2.273, 0.013) * ss(0.055, 0.085, Z) * ss(0.004, 0.016, X)
        lid = gauss(X, 0.040, 0.016) * gauss(Y, 2.262, 0.004) * ss(0.075, 0.09, Z)
        p[:, 1] += brow_left * w + 0.25 * brow_left * lid
    if smirk_left:
        w = gauss(X, 0.032, 0.012) * gauss(Y, 2.1665, 0.008) * ss(0.07, 0.10, Z) * ss(0.0, 0.015, X)
        p[:, 1] += smirk_left * w
        p[:, 0] += 0.35 * smirk_left * w
    return p


# ==== skin painting ===============================================================================================
class ValueNoise3:
    def __init__(self, seed=0, n=256):
        rng = np.random.default_rng(seed)
        self.perm = rng.permutation(n).astype(np.int64)
        self.vals = rng.random(n).astype(np.float32)
        self.n = n

    def _h(self, i, j, k):
        p, n = self.perm, self.n
        return self.vals[p[(p[(p[i % n] + j) % n] + k) % n]]

    def __call__(self, P):
        i = np.floor(P).astype(np.int64)
        f = P - i
        f = f * f * (3 - 2 * f)
        out = 0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                    out = out + w * self._h(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz)
        return out

    def fbm(self, P, octaves=4, lac=2.0, gain=0.5):
        a, s, tot = 1.0, 1.0, 0.0
        out = 0
        for o in range(octaves):
            out = out + a * self(P * s + o * 17.3)
            tot += a
            a *= gain
            s *= lac
        return out / tot


def mix(col, c, a):
    a = np.clip(a, 0, 1)[..., None]
    return col * (1 - a) + np.asarray(c, np.float32) * a


class Painter:
    """Paints the head texture from the 3D position (and normal) of every texel of the head's UV islands."""

    def __init__(self, mask, pos, nrm, base_color, base_ao, uv_keep=None, seed=7):
        self.mask = mask
        self.P = pos[mask]
        self.N = nrm[mask] / (np.linalg.norm(nrm[mask], axis=1, keepdims=True) + 1e-9)
        self.res = mask.shape[0]
        self.base = base_color
        self.base_ao = base_ao
        self.keep = uv_keep  # texels kept from base_color (mouth interior / teeth)
        self.noise = ValueNoise3(seed)
        self.noise2 = ValueNoise3(seed + 1)
        X, Y, Z = self.P[:, 0], self.P[:, 1], self.P[:, 2]
        self.X, self.Y, self.Z, self.aX = X, Y, Z, np.abs(X)
        d = self.P - HAIR_C
        self.theta = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
        self.phi = np.degrees(np.arcsin(np.clip(d[:, 1] / (np.linalg.norm(d, axis=1) + 1e-9), -1, 1)))
        self.theta_f = np.degrees(np.arctan2(self.aX, Z + 0.005))  # 0 = front of chin, 90 = toward the ear

    def skin(self, cheek_amt=0.62):
        X, Y, Z, aX = self.X, self.Y, self.Z, self.aX
        n1 = self.noise.fbm(self.P * 60.0, 4)
        n2 = self.noise2.fbm(self.P * 260.0, 3)
        col = np.tile(SKIN, (len(X), 1))
        col = mix(col, SKIN_SHADE, 0.18 * n1 + 0.06 * n2)
        ear = ss(0.070, 0.085, aX) * ss(0.03, -0.02, Z) * ss(2.17, 2.20, Y) * ss(2.31, 2.28, Y)
        col = mix(col, BLUSH, 0.25 * ear)
        col = mix(col, BLUSH, 0.22 * gauss(np.linalg.norm(self.P - NOSE_TIP, axis=1), 0, 0.016))
        col = mix(col, SKIN_SHADE, 0.10 * ss(2.10, 2.05, Y))
        for s in (-1, 1):  # rosy cheeks
            c = np.array([s * 0.047, 2.207, 0.098])
            dd = np.linalg.norm((self.P - c) * [1.0, 1.25, 1.3], axis=1)
            col = mix(col, BLUSH, cheek_amt * gauss(dd, 0, 0.026) * (0.8 + 0.4 * n1))
        col = mix(col, BLUSH, 0.10 * gauss(Y, 2.305, 0.02) * gauss(X, 0, 0.04) * ss(0.06, 0.09, Z))
        return col

    def freckles(self, col, amount=1.0, n=900, seed=3):
        rng = np.random.default_rng(seed)
        zone = (self.Z > 0.05) & (self.Y > 2.175) & (self.Y < 2.30)
        idx = np.where(zone)[0]
        if len(idx) == 0:
            return col
        pick = rng.choice(idx, size=min(len(idx), n * 6), replace=False)
        p = self.P[pick]
        dens = (gauss(np.abs(p[:, 0]), 0.025, 0.03) * gauss(p[:, 1], 2.222, 0.03)
                + 0.6 * gauss(np.abs(p[:, 0]), 0.0, 0.012) * gauss(p[:, 1], 2.225, 0.02))
        keep = rng.random(len(p)) < np.clip(dens, 0, 1) * 0.55
        p = p[keep][:n]
        r = rng.uniform(0.0006, 0.0012, len(p))
        a = rng.uniform(0.15, 0.42, len(p)) * amount
        dist, j = cKDTree(p).query(self.P, k=1, distance_upper_bound=0.0016)
        hit = np.isfinite(dist)
        w = np.zeros(len(self.P))
        w[hit] = a[j[hit]] * ss(r[j[hit]], r[j[hit]] * 0.45, dist[hit])
        return mix(col, FRECKLE, w)

    def lips(self, col):
        Y, Z, aX = self.Y, self.Z, self.aX
        front = ss(0.095, 0.110, Z)
        width = ss(MOUTH_X + 0.002, MOUTH_X - 0.006, aX)
        top = MOUTH_Y + 0.0060 + 0.0012 * gauss(aX, 0.006, 0.004) - 0.002 * ss(0.01, MOUTH_X, aX)
        up = ss(top + 0.0008, top - 0.0008, Y) * ss(MOUTH_Y - 0.0015, MOUTH_Y + 0.0005, Y)
        bot = MOUTH_Y - 0.0105 + 0.004 * ss(0.006, MOUTH_X, aX) ** 1.5
        lo = ss(bot - 0.001, bot + 0.0012, Y) * ss(MOUTH_Y + 0.0015, MOUTH_Y - 0.0005, Y)
        lip = np.maximum(up, lo) * width * front
        n = self.noise.fbm(self.P * 900.0, 2)
        col = mix(col, LIP, 0.85 * lip * (0.85 + 0.3 * n))
        col = mix(col, LIP_DARK, 0.6 * gauss(Y, MOUTH_Y, 0.0012) * width * front)
        return mix(col, LIP_DARK, 0.35 * up * width * front)

    def eyes_area(self, col):
        Z = self.Z
        for s in (-1, 1):
            d = self.P - EYE * [s, 1, 1]
            lid = gauss(d[:, 1], 0.0115, 0.0045) * gauss(d[:, 0] * s, 0.002, 0.016) * ss(0.075, 0.09, Z)
            col = mix(col, SKIN_SHADE, 0.45 * lid)
            pink = gauss(np.linalg.norm(d * [0.8, 1.6, 1.0], axis=1), 0, 0.018) * ss(0.08, 0.09, Z)
            col = mix(col, BLUSH, 0.18 * pink)
        return col

    def brows(self, col, raise_left=0.0, thick=1.0):
        X, Y, Z = self.X, self.Y, self.Z
        out = col
        nstr = self.noise.fbm(self.P * np.array([900.0, 260.0, 900.0]), 2)
        for s in (-1, 1):
            xs = X * s
            t = np.clip((xs - 0.010) / (0.064 - 0.010), 0, 1)
            yc = 2.2712 + 0.0016 * np.sin(np.pi * t * 0.9) - 0.0030 * t ** 2
            if s == 1:
                yc = yc + raise_left * (0.3 + 0.7 * np.sin(np.pi * np.clip(t * 0.8, 0, 1)))
            half = thick * (0.0064 - 0.0026 * t ** 1.3)
            inside = ss(-0.004, 0.003, xs - 0.010) * ss(0.072, 0.062, xs)
            band = ss(half, half * 0.30, np.abs(Y - yc) + 0.0012 * (nstr - 0.5)) * inside * ss(0.06, 0.08, Z)
            a = np.clip(band * (0.75 + 0.25 * nstr) * 1.15, 0, 1)
            inner = (t < 0.15)[:, None]
            c = BROW * (0.85 + 0.3 * nstr[:, None]) * (1 - 0.15 * inner) + BROW_LIGHT * 0.15 * inner
            out = out * (1 - a[:, None]) + c * a[:, None]
        return out

    def hairline(self, col, style):
        """Short-hair fade around the hair mass, dark scalp under it."""
        dph = self.phi - style.hairline(self.theta)
        n = self.noise.fbm(self.P * 900.0, 3)
        under = ss(-0.5, 1.5, dph)
        fade = ss(-5.0, 0.0, dph + 1.5 * (n - 0.5)) * (1 - under)
        fade = fade * (0.35 + 0.65 * ss(45, 70, np.abs(self.theta)))  # wider stubbly fade on the sides and back
        col = mix(col, HAIR_FADE, 0.75 * fade)
        return mix(col, HAIR_DARK, under)

    def beard(self, col, kind, color=(164, 96, 54)):
        """kind: dict(top=[(theta_f, Y)...] upper boundary, bottom, density, soul, stubble). Returns (col, region)."""
        Y, Z, aX, tf = self.Y, self.Z, self.aX, self.theta_f
        base = np.array(color, np.float32)
        dark = base * 0.62
        light = np.minimum(base * 1.32, 255)
        ytop = np.interp(tf, [a for a, _ in kind["top"]], [b for _, b in kind["top"]])
        ybot = np.interp(tf, [0, 40, 70, 95], kind.get("bottom", [2.066, 2.070, 2.085, 2.11]))
        n_edge = self.noise.fbm(self.P * 700.0, 3)
        top_edge = ss(ytop + 0.004, ytop - 0.004, Y + 0.004 * (n_edge - 0.5))
        bot_edge = ss(ybot - 0.006, ybot + 0.004, Y + 0.004 * (n_edge - 0.5))
        reg = top_edge * bot_edge * ss(-0.04, -0.01, Z + 0.02 * (aX > 0.06))
        reg = reg * (1 - ss(0.064, 0.074, aX) * ss(0.025, -0.005, Z) * ss(2.165, 2.185, Y))  # never on the ears
        lip_gap = ss(MOUTH_Y - 0.010, MOUTH_Y - 0.016, Y) + ss(MOUTH_X - 0.004, MOUTH_X + 0.004, aX)
        reg = reg * np.clip(lip_gap, 0, 1)
        if kind.get("soul", True):
            soul = (ss(0.0058, 0.0036, aX + 0.0012 * (n_edge - 0.5)) * ss(MOUTH_Y - 0.0108, MOUTH_Y - 0.0126, Y)
                    * ss(MOUTH_Y - 0.034, MOUTH_Y - 0.026, Y) * ss(0.095, 0.108, Z))
            reg = np.maximum(reg, soul)
        clump = self.noise2.fbm(self.P * np.array([260.0, 70.0, 260.0]), 2)
        strands = self.noise.fbm(self.P * np.array([800.0, 150.0, 800.0]), 2)
        streak = np.clip((np.clip(0.55 * clump + 0.45 * strands, 0, 1) - 0.5) * 2.2 + 0.5, 0, 1)
        a = np.clip(reg * kind.get("density", 1.0) * (0.8 + 0.4 * strands), 0, 1)
        c = dark[None] * (1 - streak[:, None]) + light[None] * streak[:, None]
        under = ss(0.0, -0.6, self.N[:, 1])
        edge = 1 - ss(0.25, 0.85, reg)
        c = c * (1 - 0.30 * under[:, None] - 0.20 * edge[:, None])
        col = col * (1 - a[:, None]) + c * a[:, None]
        st = kind.get("stubble", 0.0)
        if st:
            zone = ss(2.205, 2.185, Y) * ss(2.07, 2.09, Y) * ss(-0.03, 0.0, Z) * (1 - reg) * ss(0.088, 0.075, aX)
            dots = np.clip((self.noise.fbm(self.P * 3000.0, 1) - 0.55) * 4.0, 0, 1)
            col = mix(col, dark, st * zone * dots * 0.55)
            col = mix(col, SKIN_SHADE, st * zone * 0.12)
        return col, reg

    def mustache_base(self, col, color=(150, 90, 52), width=0.030):
        Y, Z, aX = self.Y, self.Z, self.aX
        reg = (ss(MOUTH_Y + 0.0035, MOUTH_Y + 0.0075, Y) * ss(SUBNASALE_Y - 0.001, SUBNASALE_Y - 0.005, Y)
               * ss(width + 0.003, width - 0.004, aX) * ss(0.10, 0.112, Z))
        reg = reg * (1 - 0.6 * gauss(aX, 0, 0.003))
        return mix(col, np.array(color, np.float32) * 0.85, 0.65 * reg)

    def compose(self, style, beard_kind, brow_raise=0.0, brow_thick=1.0, freckle_amt=1.0, beard_color=(164, 96, 54),
                stache_color=(150, 90, 52), cheek_amt=0.62):
        col = self.skin(cheek_amt)
        col = self.freckles(col, freckle_amt)
        col = self.eyes_area(col)
        col = self.lips(col)
        col = self.mustache_base(col, stache_color)
        col, breg = self.beard(col, beard_kind, beard_color)
        col = self.brows(col, raise_left=brow_raise, thick=brow_thick)
        col = self.hairline(col, style)
        img = self.base.copy()
        img[self.mask] = col
        if self.keep is not None:
            img[self.keep] = self.base[self.keep]
        return dilate(img, self.mask, 10), breg

    def ao(self, soften=0.75):
        """Young skin: blur the old wrinkles out of the face front, keep ears / eye sockets / nostrils / mouth line."""
        ao = self.base_ao.copy()
        blur = gaussian_filter(ao, self.res / 256.0)
        X, Y, Z, aX = self.X, self.Y, self.Z, self.aX
        keep = np.zeros(len(X))
        for s in (-1, 1):
            keep = np.maximum(keep, gauss(np.linalg.norm(self.P - EYE * [s, 1, 1], axis=1), 0, 0.016))
        keep = np.maximum(keep, ss(0.072, 0.082, aX) * ss(0.04, -0.01, Z))
        keep = np.maximum(keep, gauss(np.linalg.norm(self.P - NOSE_TIP + [0, 0.008, 0.012], axis=1), 0, 0.012))
        keep = np.maximum(keep, gauss(Y, MOUTH_Y, 0.002) * ss(MOUTH_X + 0.004, MOUTH_X - 0.004, aX))
        w = soften * (1 - np.clip(keep, 0, 1))
        a = ao[self.mask] * (1 - w) + blur[self.mask] * w
        a = 1 - (1 - a) * (1 - 0.35 * w)
        out = ao.copy()
        out[self.mask] = a
        return out


def vertex_beard_weights(pos, nrm, tris, kind, seed):
    """The texture's beard region evaluated at the vertices, smoothed over the mesh (drives the beard's volume)."""
    n = len(pos)
    vp = Painter(np.ones((1, n), bool), pos[None], nrm[None], np.zeros((1, n, 3)), np.zeros((1, n)), seed=seed)
    _, w = vp.beard(np.zeros((n, 3), np.float32), kind, BEARD_COLOR)
    return mesh_smooth(w, tris, 4)


def hazel_eye(eye_tex, seed=2, inner=(156, 104, 46), mid=(118, 126, 68), outer=(78, 88, 52)):
    """Hazel iris (golden centre, green-brown rim) on Kelvin's eye texture; keeps the highlight."""
    t = eye_tex.astype(np.float32).copy()
    H, W = t.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = 128.0 * W / 256, 128.0 * H / 256
    r = np.hypot(xx - cx, yy - cy) * 256.0 / W
    ang = np.arctan2(yy - cy, xx - cx)
    rng = np.random.default_rng(seed)
    streak = np.zeros_like(r)
    for _ in range(5):
        f = rng.integers(9, 40)
        streak += np.sin(ang * f + rng.uniform(0, 6.3)) * rng.uniform(0.3, 1.0)
    streak = 0.5 + 0.5 * streak / 3.0
    iris = (r > 14.6) & (r < 27.6)
    hi = t[..., :3].mean(-1) > 150
    a = np.clip((r - 15.5) / 5.0, 0, 1)[..., None]
    b = np.clip((r - 22.0) / 5.0, 0, 1)[..., None]
    c = np.array(inner) * (1 - a) + np.array(mid) * a
    c = c * (1 - b) + np.array(outer) * b
    c = c * (0.78 + 0.4 * streak[..., None])
    sel = iris & ~hi
    t[..., :3][sel] = c[sel]
    return t


# ==== hair geometry ===============================================================================================
def sph(theta_deg, phi_deg):
    t, p = np.radians(theta_deg), np.radians(phi_deg)
    return np.stack([np.sin(t) * np.cos(p), np.sin(p), np.cos(t) * np.cos(p)], -1)


class Scalp:
    """Radius of the head surface seen from HAIR_C, by direction (one ray cast per grid direction)."""

    def __init__(self, pos, tris, dth=3.0, dph=3.0):
        self.th = np.arange(-180.0, 180.0 + dth, dth)
        self.ph = np.arange(-45.0, 90.0 + dph, dph)
        T, Pp = np.meshgrid(self.th, self.ph, indexing="ij")
        d = sph(T.ravel(), Pp.ravel())
        t, _, _ = ray_mesh(np.repeat(HAIR_C[None], len(d), 0), d, pos, tris, nearest=False)
        r = t.reshape(T.shape)
        bad = ~np.isfinite(r)
        if bad.any():
            r[bad] = np.nanmedian(r)
        self.r = r

    def radius(self, d):
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        th = np.degrees(np.arctan2(d[..., 0], d[..., 2]))
        ph = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))
        fi = (th - self.th[0]) / (self.th[1] - self.th[0])
        fj = (np.clip(ph, self.ph[0], self.ph[-1]) - self.ph[0]) / (self.ph[1] - self.ph[0])
        i0 = np.clip(np.floor(fi).astype(int), 0, len(self.th) - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, len(self.ph) - 2)
        a, b = fi - i0, fj - j0
        r = self.r
        return (r[i0, j0] * (1 - a) * (1 - b) + r[i0 + 1, j0] * a * (1 - b)
                + r[i0, j0 + 1] * (1 - a) * b + r[i0 + 1, j0 + 1] * a * b)

    def point(self, d, h):
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return HAIR_C + d * (self.radius(d) + h)[..., None]


def slerp_path(dirs, n):
    """Smooth path through unit directions (Catmull-Rom on vectors, renormalised)."""
    P = np.asarray(dirs, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    seg = len(P) - 3
    for s in np.linspace(0, 1, n):
        x = s * seg
        i = min(int(x), seg - 1)
        t = x - i
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        v = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def catmull(vals, n):
    v = np.asarray(vals, float)
    P = np.concatenate([[2 * v[0] - v[1]], v, [2 * v[-1] - v[-2]]])
    seg = len(P) - 3
    out = []
    for q in np.linspace(0, 1, n):
        x = q * seg
        i = min(int(x), seg - 1)
        t = x - i
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)


def loft(center, up, width, thick, K=10, under=0.45):
    """Closed tube along `center` [n, 3] with a lens section (width along the binormal, thickness along `up`).

    UV: u runs around the tube (K + 1 columns, seam duplicated), v along it (0 root .. 1 tip)."""
    n = len(center)
    T = np.gradient(center, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    U = up - T * np.sum(up * T, 1, keepdims=True)
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    B = np.cross(T, U)
    a = np.linspace(0, 2 * np.pi, K + 1)
    ca, sa = np.cos(a), np.sin(a)
    sec_u = np.where(sa > 0, sa, under * sa)
    pos = (center[:, None, :] + B[:, None, :] * (width[:, None, None] * 0.5 * ca[None, :, None])
           + U[:, None, :] * (thick[:, None, None] * 0.5 * sec_u[None, :, None])).reshape(-1, 3)
    vv, uu = np.meshgrid(np.linspace(0, 1, n), a / (2 * np.pi), indexing="ij")
    uv = np.stack([uu.ravel(), vv.ravel()], 1)
    K1 = K + 1
    i, k = np.meshgrid(np.arange(n - 1), np.arange(K), indexing="ij")
    a0 = (i * K1 + k).ravel()
    a1, b0 = a0 + 1, a0 + K1
    b1 = b0 + 1
    tris = np.concatenate([np.stack([a0, b0, a1], 1), np.stack([a1, b0, b1], 1)])
    return pos, uv, tris.astype(np.int64)


# hairline elevation (deg) by azimuth (deg, 0 = front, + = character left); symmetric
HL_T = np.array([0, 18, 30, 42, 52, 60, 66, 72, 80, 90, 100, 115, 135, 160, 180], float)
HL_P = np.array([40, 40.5, 42, 41, 34, 24, 12, 0, 12, 27, 22, 5, -10, -22, -26], float)


def flow_back(d):
    """Groove coordinate for hair combed front to back (angle around the front-back axis), and an 'along' one."""
    q = np.degrees(np.arctan2(d[..., 0], d[..., 1] + 1e-9))
    along = np.degrees(np.arctan2(d[..., 2], np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)))
    return q, along


def groove_profile(q, along, dq, wave_amp, wave_len, sharp=0.6, seed=0):
    rng = np.random.default_rng(seed)
    w = wave_amp * np.sin(2 * np.pi * along / wave_len + rng.uniform(0, 6.28))
    x = (q + w) / dq
    x = x + 0.25 * np.sin(x * 0.37 + 1.3)  # slightly irregular clump widths
    return np.abs(np.sin(np.pi * x)) ** sharp, x


class StyleB:
    """'Bigodao': tall glossy pompadour with a side part (character's right), very short faded sides."""
    name = "B"
    colors = dict(dark=(26, 17, 11), base=(70, 45, 29), light=(150, 100, 64), tip=(120, 80, 52))
    ramp0, ramp_len = 0.22, 0.16

    def __init__(self, seed=21):
        self.seed = seed

    def hairline(self, th):
        th = np.asarray(th, float)
        return np.interp(np.abs(th), HL_T, HL_P) + 0.5 * np.sin(np.radians(th) * 7.0) * ss(60, 20, np.abs(th))

    @staticmethod
    def _th(d):
        return np.degrees(np.arctan2(d[..., 0], d[..., 2]))

    def _grooves(self, d):
        q, along = flow_back(d)
        return groove_profile(q, along, 11.0, 0.2 + 0.6 * ss(0.4, 0.8, d[..., 1]), 50.0, sharp=0.5, seed=self.seed)

    def thick(self, d):
        top = ss(0.35, 0.9, d[..., 1])
        base = 0.0034 + 0.0060 * top
        quiff = 0.036 * np.exp(-np.sum((d - sph(np.array(4.0), np.array(60.0))) ** 2, -1) / 0.20)
        crown = 0.008 * np.exp(-np.sum((d - sph(np.array(0.0), np.array(100.0))) ** 2, -1) / 0.45)
        p, _ = self._grooves(d)
        g = 1.0 - (0.22 * ss(0.35, 0.75, d[..., 1]) + 0.02) * (1 - p)
        part = 1 - 0.45 * np.exp(-((self._th(d) + 30) / 2.6) ** 2) * ss(0.35, 0.6, d[..., 1]) * ss(-0.3, 0.2, d[..., 2])
        return (base + (quiff + crown) * ss(0.25, 0.55, d[..., 1] + 0.3 * (np.abs(self._th(d)) < 70))) * g * part

    def color(self, d, v):
        c = self.colors
        p, x = self._grooves(d)
        fine = 0.5 + 0.5 * np.sin(np.pi * x * 9.0)
        top = ss(0.3, 0.8, d[..., 1])
        con = 0.12 + 0.88 * top ** 1.5
        t = np.clip(0.55 + con * (0.5 * p ** 0.8 + 0.12 * fine - 0.33), 0, 1)
        col = np.array(c["dark"]) * (1 - t[..., None]) + np.array(c["base"]) * t[..., None]
        hi = np.clip((p - 0.7) / 0.3, 0, 1) * (0.5 + 0.5 * fine) * top ** 1.5
        col = col * (1 - 0.6 * hi[..., None]) + np.array(c["light"]) * 0.6 * hi[..., None]
        part = np.exp(-((self._th(d) + 30) / 2.0) ** 2) * ss(0.35, 0.6, d[..., 1]) * ss(-0.3, 0.2, d[..., 2])
        col = col * (1 - 0.6 * part[..., None])
        fade = 1 - ss(0.15, 0.55, d[..., 1] + 0.25 * ss(0.4, 0.9, d[..., 2]))  # faded sides: lighter and finer
        col = col * (1 - 0.35 * fade[..., None]) + np.array((120, 84, 64)) * 0.35 * fade[..., None]
        root = np.clip(1 - (v - 0.03) / 0.05, 0, 1)[..., None] * 0.5
        return col * (1 - root) + np.array(c["dark"]) * 0.7 * root

    def occlusion(self, d, v):
        """Baked AO for the hair (1 = open): darker in the grooves, the part and at the roots."""
        p, _ = self._grooves(d)
        top = ss(0.3, 0.8, d[..., 1])
        part = np.exp(-((self._th(d) + 30) / 2.4) ** 2) * ss(0.35, 0.6, d[..., 1]) * ss(-0.3, 0.2, d[..., 2])
        root = np.clip(1 - (v - 0.03) / 0.06, 0, 1)
        return np.clip(1.0 - (0.10 + 0.30 * top) * (1 - p) - 0.35 * part - 0.45 * root, 0.2, 1.0)

    def shell_t(self, d):
        ph = np.degrees(np.arcsin(np.clip(d[..., 1], -1, 1)))
        ph0 = self.hairline(self._th(d))
        return np.clip((ph - ph0) / (90.0 - ph0), 0, 1)

    def thick_t(self, d, t=None):
        if t is None:
            t = self.shell_t(d)
        return self.thick(d) * (self.ramp0 + (1 - self.ramp0) * ss(0.0, self.ramp_len, t))

    def locks(self, scalp, n_along=28, K=12, seed=None):
        """Three big glossy rolls on the pompadour front, curling back over the top: list of (pos, uv, tris)."""
        rng = np.random.default_rng(self.seed + 5 if seed is None else seed)
        out = []
        for th0, lift, w in ((-16, 0.010, 0.040), (4, 0.012, 0.044), (24, 0.009, 0.038)):
            th = th0 + rng.uniform(-1.5, 1.5)
            rng.random()  # (the concept's texture offset draw, kept so the layout matches it)
            p0 = self.hairline(np.array(th)) + 4.0
            dirs = [sph(th, p0), sph(th + 2, p0 + 12), sph(th + 5, 72), sph(th + 7, 92), sph(th + 8, 112)]
            dd = slerp_path(dirs, n_along)
            extra = catmull([0.000, lift, lift * 0.8, lift * 0.4, 0.003], n_along)
            s = np.linspace(0, 1, n_along)
            center = scalp.point(dd, self.thick_t(dd) * 0.82 + extra)
            wv = 0.5 + 0.5 * np.clip(s / 0.2, 0, 1) ** 0.6
            wv *= (1 - np.clip((s - 0.6) / 0.4, 0, 1)) ** 0.8
            out.append(loft(center, dd, w * np.maximum(wv, 0.03), 0.013 * np.maximum(wv, 0.05), K=K, under=0.3))
        return out


def shell_segment(scalp, style, th, n_t, wall_in=0.003):
    """Hair mass over the scalp for the azimuths `th` (deg): an inner wall ring under the hairline, then rows up to
    the crown pole. Returns (pos, s, v, tris, TH, PH); s in [0, 1] across the segment, v = 0 at the wall ring,
    0.03 at the hairline, 1 at the pole."""
    th = np.asarray(th, float)
    t = np.linspace(0, 1, n_t)
    ph0 = style.hairline(th)
    d0 = sph(th, ph0)
    rows_P = [HAIR_C + d0 * (scalp.radius(d0) - wall_in)[:, None]]
    rows_PH, rows_V = [ph0], [np.zeros_like(th)]
    for tk in t:
        ph = ph0 + tk * (90.0 - ph0)
        d = sph(th, ph)
        rows_P.append(HAIR_C + d * (scalp.radius(d) + style.thick_t(d, tk))[:, None])
        rows_PH.append(ph)
        rows_V.append(np.full_like(th, 0.03 + 0.97 * tk))
    P = np.stack(rows_P)
    R, Nc = P.shape[:2]
    pos = P.reshape(-1, 3)
    TH = np.tile(th, R)
    PH = np.stack(rows_PH).ravel()
    V = np.stack(rows_V).ravel()
    S = np.tile((th - th[0]) / (th[-1] - th[0]), R)
    i, j = np.meshgrid(np.arange(R - 1), np.arange(Nc - 1), indexing="ij")
    a = (i * Nc + j).ravel()
    b, c = a + 1, a + Nc
    d = c + 1
    tris = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    cen = pos[tris].mean(1) - HAIR_C
    if np.sum(np.einsum("ij,ij->i", fn, cen) > 0) < 0.5 * len(tris):
        tris = tris[:, [0, 2, 1]]
    return pos, S, V, tris.astype(np.int64), TH, PH


# ---- mustache -----------------------------------------------------------------------------------------------------
def _resample(pts, n):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])], 1), t / s[-1]


def _smooth_path(pts, it=3):
    p = pts.copy()
    for _ in range(it):
        p[1:-1] = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return p


def spiral(x0, y0, heading_deg, radius, turns, n=40, tighten=0.55):
    """2D spiral starting at (x0, y0) along the heading, curling upward."""
    h = np.radians(heading_deg)
    cx = x0 - radius * np.sin(h)
    cy = y0 + radius * np.cos(h)
    a = h - np.pi / 2 + np.linspace(0, 2 * np.pi * turns, n)
    r = radius * (1 - tighten * np.linspace(0, 1, n))
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


STACHE_PATH = np.vstack([
    [(0.0012, 2.1800), (0.007, 2.1790), (0.015, 2.1770), (0.024, 2.1740), (0.033, 2.1715), (0.041, 2.1705), (0.049, 2.1720)],
    spiral(0.049, 2.1720, 15, 0.0075, 1.35, n=40, tighten=0.6)[1:]])


def stache_height(s):
    return 0.0030 + 0.0075 * np.sin(np.pi * np.clip(s / 0.5, 0, 1)) ** 0.7 * (s < 0.5) + 0.0016 * (1 - s) + 0.0007


def stache_thick(s):
    return 0.0026 + 0.0030 * np.sin(np.pi * np.clip(s / 0.5, 0, 1)) * (s < 0.5) + 0.0014 * (1 - s)


def mustache(head_pos, head_tris, n_along=70, K=10, float_tip=0.008):
    """Big waxed handlebar with full spiral curls, laid on the upper lip: list of two (pos, uv, tris) halves."""
    pts, s = _resample(_smooth_path(STACHE_PATH, 4), n_along)
    n = len(pts)
    orig = np.stack([pts[:, 0], pts[:, 1], np.full(n, 0.35)], 1)
    dirs = np.tile([0.0, 0.0, -1.0], (n, 1))
    near = np.abs(head_pos[head_tris].mean(1)[:, 1] - MOUTH_Y) < 0.06
    tris = head_tris[near]
    t, hit, tri = ray_mesh(orig, dirs, head_pos, tris, nearest=True)
    ok = np.isfinite(t)
    v0, v1, v2 = head_pos[tris[:, 0]], head_pos[tris[:, 1]], head_pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    N = np.tile([0.0, 0.0, 1.0], (n, 1))
    N[ok] = fn[tri[ok]]
    N[N[:, 2] < 0] *= -1
    zs = np.where(ok, hit[:, 2], np.nan)
    if not ok.any():
        raise RuntimeError("The mustache path does not meet the face")
    if (~ok).any():
        good = np.where(ok)[0]
        zs = np.interp(np.arange(n), good, zs[good])
    for _ in range(6):
        zs[1:-1] = 0.25 * zs[:-2] + 0.5 * zs[1:-1] + 0.25 * zs[2:]
        N[1:-1] = 0.25 * N[:-2] + 0.5 * N[1:-1] + 0.25 * N[2:]
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    hgt, thk = stache_height(s), stache_thick(s)
    flo = float_tip * np.clip((s - 0.55) / 0.45, 0, 1) ** 1.2  # waxed tips float off the cheek
    zc = zs + thk * 0.5 + 0.0008 + flo
    zc = np.maximum.accumulate(np.where(s > 0.6, zc, -1)) * (s > 0.6) + zc * (s <= 0.6)
    center = np.stack([pts[:, 0], pts[:, 1], zc], 1)
    blend = np.clip((s - 0.6) / 0.4, 0, 1)[:, None]
    up = N * (1 - blend) + np.array([0, 0, 1.0]) * blend
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = []
    for side in (1, -1):
        p, uv, tr = loft(center * [side, 1, 1], up * [side, 1, 1], hgt, thk, K=K, under=0.5)
        if side == -1:
            tr = tr[:, [0, 2, 1]]
        out.append((p, uv, tr))
    return out


def strand_tex(dark, base, light, seed=0, H=256, W=192, root_dark=0.55, tip_light=0.25):
    """Strand texture for tubes: rows run along the clump (v: 0 root -> 1 tip), columns around it (u)."""
    rng = np.random.default_rng(seed)
    dark, base, light = (np.array(c, np.float32) for c in (dark, base, light))
    u = np.linspace(0, 1, W, endpoint=False)
    col = np.zeros(W, np.float32)
    for _ in range(6):
        f = rng.integers(3, 40)
        col += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * (f * u + rng.random()))
    col += rng.normal(0, 0.8, W)
    col = np.convolve(np.concatenate([col[-3:], col, col[:3]]), np.ones(3) / 3, mode="same")[3:-3]
    col = (col - col.min()) / (col.max() - col.min() + 1e-6)
    v = np.linspace(0, 1, H)[:, None]
    along = 0.5 + 0.5 * np.sin(2 * np.pi * (v * rng.uniform(1.0, 2.5) + rng.random()))
    t = np.clip(0.65 * col[None, :] + 0.2 * along, 0, 1)
    img = dark[None, None] * (1 - t[..., None]) + base[None, None] * t[..., None]
    hi = np.clip((col[None, :] - 0.72) / 0.28, 0, 1) * (0.4 + 0.6 * along)
    img = img * (1 - hi[..., None] * 0.6) + light[None, None] * hi[..., None] * 0.6
    r = np.clip(1 - v / 0.25, 0, 1) * root_dark
    img = img * (1 - r[..., None]) + dark[None, None] * 0.7 * r[..., None]
    tl = np.clip((v - 0.7) / 0.3, 0, 1) * tip_light
    img = img * (1 - tl[..., None]) + light[None, None] * tl[..., None]
    return img.astype(np.float32)


# ==== texture atlas in the hidden scalp ===========================================================================
def hidden_scalp(mask, pos_map, style, margin_deg=6.0):
    """Head texels that the hair mass covers (well above the hairline), so they can hold the hair's own textures."""
    hid = np.zeros(mask.shape, bool)
    d = pos_map[mask] - HAIR_C
    th = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
    ph = np.degrees(np.arcsin(np.clip(d[:, 1] / (np.linalg.norm(d, axis=1) + 1e-9), -1, 1)))
    hid[mask] = ph - style.hairline(th) > margin_deg
    return hid


def _max_rect(m):
    """Largest all-True axis-aligned rectangle: (area, x, y, w, h)."""
    H, W = m.shape
    h = np.zeros(W, int)
    best = (0, 0, 0, 0, 0)
    for y in range(H):
        h = np.where(m[y], h + 1, 0)
        st = []
        for x in range(W + 1):
            cur = h[x] if x < W else 0
            start = x
            while st and st[-1][1] >= cur:
                s, hh = st.pop()
                if hh * (x - s) > best[0]:
                    best = (hh * (x - s), s, y - hh + 1, x - s, hh)
                start = s
            st.append((start, cur))
    return best


def atlas_rects(hidden, count=6, cell=4, margin_cells=3):
    """The largest free rectangles (x, y, w, h in texels, multiples of 4) in the hidden scalp, largest first."""
    from scipy.ndimage import binary_erosion
    R = hidden.shape[0]
    n = R // cell
    small = hidden[: n * cell, : n * cell].reshape(n, cell, n, cell).all(axis=(1, 3))
    m = binary_erosion(small, iterations=margin_cells)
    rects = []
    for _ in range(count):
        a, x, y, w, h = _max_rect(m)
        if a == 0:
            break
        rects.append((x * cell, y * cell, w * cell, h * cell))
        m[max(0, y - margin_cells): y + h + margin_cells, max(0, x - margin_cells): x + w + margin_cells] = False
    return rects


def rect_uv(rect, s, t, res, pad=4):
    """Map (s, t) in [0, 1]^2 into a rectangle of the head texture (u, v in [0, 1])."""
    x, y, w, h = rect
    u = (x + pad + 0.5 + s * (w - 2 * pad - 1)) / res
    v = (y + pad + 0.5 + t * (h - 2 * pad - 1)) / res
    return np.stack([u, v], -1)


def rect_grid(rect, pad=4):
    """(s, t) of every texel of a rectangle (inverse of rect_uv, clipped), shape (h, w)."""
    x, y, w, h = rect
    xx = np.arange(w)[None, :].repeat(h, 0)
    yy = np.arange(h)[:, None].repeat(w, 1)
    s = np.clip((xx - pad) / (w - 2 * pad - 1), 0, 1)
    t = np.clip((yy - pad) / (h - 2 * pad - 1), 0, 1)
    return s, t


def _resize(img, w, h):
    from PIL import Image
    out = []
    for c in range(img.shape[2]):
        out.append(np.asarray(Image.fromarray(img[..., c].astype(np.float32), "F").resize((w, h), Image.BILINEAR)))
    return np.stack(out, -1)


SHELL_SEGMENTS = ((-60.0, 60.0), (60.0, 180.0), (-180.0, -60.0))  # front, character's left side, right side
LOD_DETAIL = {
    0: dict(dth=2.0, n_t=44, locks=(28, 12), stache=(70, 10)),
    1: dict(dth=4.0, n_t=28, locks=(18, 8), stache=(40, 8)),
    2: dict(dth=8.0, n_t=16, locks=None, stache=(24, 6)),
}


def build_hair(head_pos, head_tris, mask, pos_map, style=None):
    """Hair mass, locks and mustache for every level of detail, with their UVs in the hidden scalp of the head
    texture, and the texture patches to paint there.

    head_pos / head_tris: the final LOD0 head (glTF metres). mask / pos_map: the head's UV raster (texel -> 3D point).
    Returns dict(lods={lod: dict(pos, nrm, uv, tris, part)}, patches=[(rect, rgb, ao)], rects=[...])."""
    style = style or StyleB()
    res = mask.shape[0]
    hidden = hidden_scalp(mask, pos_map, style)
    rects = atlas_rects(hidden, count=6)
    if len(rects) < 5 or min(r[2] * r[3] for r in rects[:3]) < 160 * 160 or min(r[2] * r[3] for r in rects[3:5]) < 48 * 96:
        raise RuntimeError(f"Not enough hidden scalp texture for the hair: {rects}")
    # the three big rectangles hold the hair mass (front gets the largest), the next two the locks and the mustache
    seg_rects = list(rects[:3])
    lock_rect, stache_rect = rects[3], rects[4]

    patches = []
    for (t0, t1), rect in zip(SHELL_SEGMENTS, seg_rects):
        s, t = rect_grid(rect)
        th = t0 + s * (t1 - t0)
        v = t
        ph0 = style.hairline(th)
        tk = np.clip((v - 0.03) / 0.97, 0, 1)
        d = sph(th, ph0 + tk * (90.0 - ph0))
        patches.append((rect, style.color(d, v).astype(np.float32), style.occlusion(d, v).astype(np.float32)))
    c = style.colors
    for rect, tex, rd in ((lock_rect, strand_tex(c["dark"], c["base"], c["light"], seed=3, root_dark=0.15, tip_light=0.35), 0.15),
                          (stache_rect, strand_tex(np.array(STACHE_COLOR) * 0.55, STACHE_COLOR,
                                                   np.minimum(np.array(STACHE_COLOR) * 1.35, 255), seed=4, root_dark=0.0,
                                                   tip_light=0.2), 0.0)):
        x, y, w, h = rect
        img = _resize(tex, w, h)  # columns run around the tube (u), rows along it (v)
        s, t = rect_grid(rect)
        ao = 0.82 + 0.18 * np.clip(t / 0.25, 0, 1) if rd else np.full((h, w), 0.9)
        patches.append((rect, img, ao.astype(np.float32)))

    scalp = Scalp(head_pos, head_tris)
    lods = {}
    for lod, det in LOD_DETAIL.items():
        P, UV, T, part = [], [], [], []
        n = 0
        for (t0, t1), rect in zip(SHELL_SEGMENTS, seg_rects):
            nth = int(round((t1 - t0) / det["dth"]))
            pos, S, V, tris, _, _ = shell_segment(scalp, style, np.linspace(t0, t1, nth + 1), det["n_t"])
            P.append(pos)
            UV.append(rect_uv(rect, S, V, res))
            T.append(tris + n)
            part += [0] * len(pos)
            n += len(pos)
        if det["locks"]:
            for pos, uv, tris in style.locks(scalp, *det["locks"]):
                P.append(pos)
                UV.append(rect_uv(lock_rect, uv[:, 0], uv[:, 1], res))
                T.append(tris + n)
                part += [1] * len(pos)
                n += len(pos)
        for pos, uv, tris in mustache(head_pos, head_tris, *det["stache"]):
            P.append(pos)
            UV.append(rect_uv(stache_rect, uv[:, 0], uv[:, 1], res))
            T.append(tris + n)
            part += [2] * len(pos)
            n += len(pos)
        pos = np.concatenate(P)
        tris = np.concatenate(T)
        nrm = weld_normals(pos, tris, tol=1e-6)
        lods[lod] = dict(pos=pos, nrm=nrm, uv=np.concatenate(UV), tris=tris, part=np.array(part, np.int8))
    return dict(lods=lods, patches=patches, rects=rects, hidden=hidden)


def paint_patches(color, ao, normal, patches, hidden, alpha=None, ao_ref=1.0, nrm_ref=(128, 128, 255), alpha_ref=None):
    """Write the hair's texture patches into the head textures (in place); nrm_ref is the value for the first channels
    of `normal`. The patches' borders are smeared out over the rest of the hidden scalp a little, so mips and filtering
    do not pick up the scalp colour at the edges."""
    res = color.shape[0]
    for rect, rgb, occ in patches:
        x, y, w, h = rect
        color[y:y + h, x:x + w, :3] = rgb
        ao[y:y + h, x:x + w] = occ * ao_ref
        normal[y:y + h, x:x + w, :len(nrm_ref)] = nrm_ref
        if alpha is not None and alpha_ref is not None:
            alpha[y:y + h, x:x + w] = alpha_ref
        # smear the borders 8 texels out (inside the hidden scalp only)
        x0, x1, y0, y1 = max(x - 8, 0), min(x + w + 8, res), max(y - 8, 0), min(y + h + 8, res)
        yy = np.clip(np.arange(y0, y1), y, y + h - 1)
        xx = np.clip(np.arange(x0, x1), x, x + w - 1)
        ring = hidden[y0:y1, x0:x1].copy()
        ring[y - y0:y - y0 + h, x - x0:x - x0 + w] = False
        for arr in (color, normal):
            src = arr[np.ix_(yy, xx)]
            sub = arr[y0:y1, x0:x1]
            sub[ring] = src[ring]
        src = ao[np.ix_(yy, xx)]
        sub = ao[y0:y1, x0:x1]
        sub[ring] = src[ring]
        if alpha is not None and alpha_ref is not None:
            alpha[y0:y1, x0:x1][ring] = alpha_ref


def xyz_to_hemioct(nrm_rgba: np.ndarray) -> np.ndarray:
    """Head normal map as the game reads it (compiler notes "Mip HemiOctIsoRoughness_RG_B"): hemi-octahedral normal in
    RG, roughness in B, A = 255. Input: Source2Viewer's decompiled form, XYZ normal in RGB and roughness in A (0-255)."""
    n = nrm_rgba[..., :3].astype(np.float64) / 255.0 * 2.0 - 1.0
    n[..., 2] = np.maximum(n[..., 2], 0.02)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    s = np.abs(n[..., 0]) + np.abs(n[..., 1]) + n[..., 2]
    px, py = n[..., 0] / s, n[..., 1] / s
    out = np.dstack([((px + py) * 0.5 + 0.5) * 255.0, ((px - py) * 0.5 + 0.5) * 255.0,
                     nrm_rgba[..., 3].astype(np.float64), np.full(px.shape, 255.0)])
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
