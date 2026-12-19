"""Skill 2 (Ice Path) floor, in two versions (config.SKILL2_FLOOR picks one):

  * "casca": ripe mango skin, the floor of option 1 of the concepts. Yellow and orange with a red blush, green
    patches, pale lenticel dots and the 7K sticker. Glossy, like the fruit.
  * "galho": the bark of an old mango branch. Big scaly plates split by deep dark fissures, fine grain, a few lichen
    patches and only a little white rot.

The path is two things in the game, and both get the same surface:
  * the floating pieces (models/props_gameplay/ice_path_body.vmdl, a puffy cloud-shaped slab on
    models/abilities/materials/ice_path.vmat). Their colour tile is ice_path_color_png_5abfa2f6 (2048 x 2048,
    seamless, x across the path, y along it). In the game one tile covers about 5 m: each piece shows about half
    of it.
  * the stain it leaves when it runs on the floor (a projected decal, kelvin_ice_path_ground_projected.vmat): one
    texture per decal square. The surface sits on a lobed patch with soft edges, so the overlapping squares make a
    round-edged stain, not the hard polygons of a flat colour.

Normal maps are written the way the game's own are compiled (the textures' compiler notes say "Mip
HemiOctIsoRoughness_RG_B"): the normal hemi-octahedral in RG, roughness in B. A plain XYZ normal in RGB is read
by the game as a flat, fully rough surface, which is why the first bark floor looked like cardboard.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from mango_branch_art import C, WrapPainter, _wrap_blur, mix, pfbm, ramp, ss, warp, white_rot

F = np.float32
KINDS = ("casca", "galho")
TILE_M = 5.0  # metres of path one colour tile covers in the game (measured on the friend's screenshots)


# ---- normal maps ------------------------------------------------------------------------------------------------
def hemioct_normal_roughness(hgt: np.ndarray, rough: np.ndarray, strength: float) -> np.ndarray:
    """NormalRoughness texture (uint8 RGBA) from a seamless height map: hemi-octahedral normal in RG, roughness in
    B, A = 255. strength is the slope scale for a 1024-px tile (scaled with the size, so it is the same in metres)."""
    N = hgt.shape[0]
    st = strength * (N / 1024.0)
    gx = (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)) * 0.5 * st
    gy = (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0)) * 0.5 * st
    n = np.dstack([-gx, -gy, np.ones_like(hgt)]).astype(np.float64)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    s = np.abs(n[..., 0]) + np.abs(n[..., 1]) + n[..., 2]
    px, py = n[..., 0] / s, n[..., 1] / s
    out = np.dstack([(px + py) * 0.5 + 0.5, (px - py) * 0.5 + 0.5, np.clip(rough, 0, 1), np.ones_like(px)])
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def hemioct_decode(tex: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of hemioct_normal_roughness (for previews and tests): (unit normals (H, W, 3), roughness (H, W))."""
    e = tex[..., :2].astype(np.float64) / 255.0 * 2.0 - 1.0
    px, py = (e[..., 0] + e[..., 1]) * 0.5, (e[..., 0] - e[..., 1]) * 0.5
    n = np.dstack([px, py, 1.0 - np.abs(px) - np.abs(py)])
    return n / np.linalg.norm(n, axis=2, keepdims=True), tex[..., 2].astype(np.float64) / 255.0


# ---- version "casca": ripe mango skin -----------------------------------------------------------------------------
def _paste_sticker(col, cover, sticker_rgba, cx, cy, width_px, ang_deg):
    """Alpha-paste the sticker into the seamless tile (wrapping) at (cx, cy), unmirrored, rotated."""
    N = col.shape[0]
    h_px = int(round(sticker_rgba.shape[0] * width_px / sticker_rgba.shape[1]))
    s = cv2.resize(sticker_rgba, (int(width_px), h_px), interpolation=cv2.INTER_AREA)
    diag = int(math.ceil(math.hypot(*s.shape[:2]))) + 4
    canvas = np.zeros((diag, diag, 4), F)
    y0, x0 = (diag - s.shape[0]) // 2, (diag - s.shape[1]) // 2
    canvas[y0:y0 + s.shape[0], x0:x0 + s.shape[1]] = s
    rot = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((diag / 2, diag / 2), ang_deg, 1.0), (diag, diag),
                         flags=cv2.INTER_LINEAR)
    ys = (np.arange(diag) + int(round(cy - diag / 2))) % N
    xs = (np.arange(diag) + int(round(cx - diag / 2))) % N
    a = rot[..., 3:4]
    col[np.ix_(ys, xs)] = col[np.ix_(ys, xs)] * (1 - a) + rot[..., :3] * a
    cover[np.ix_(ys, xs)] = np.maximum(cover[np.ix_(ys, xs)], a[..., 0])


def skin_tile(N: int = 2048, seed: int = 21, sticker_rgba: np.ndarray | None = None):
    """Ripe mango skin. Returns (colour (N, N, 3) 0..1, height (N, N), roughness (N, N), sticker coverage (N, N)).

    The colour follows a 'ripeness' field made mostly of big soft patches (a piece of the path shows half a tile, so
    each piece gets green, yellow, orange and red), with a gentle lean to green at the two sides of the tile, as in
    the concept."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N].astype(F)
    u = (xx + 0.5) / N
    cen = 1 - np.abs(2 * u - 1)
    wx = (pfbm(N, N, rng, (2, 3), 3) - 0.5) * N * 0.20
    wy = (pfbm(N, N, rng, (2, 3), 3) - 0.5) * N * 0.20
    big = warp(pfbm(N, N, rng, (3, 3), 3), wx, wy)
    n1 = warp(pfbm(N, N, rng, (4, 4), 4), wx, wy)
    n2 = warp(pfbm(N, N, rng, (10, 10), 3), wx * 0.5, wy * 0.5)
    n3 = pfbm(N, N, rng, (90, 90), 2)
    ripe = 0.50 * big + 0.26 * cen + 0.28 * n1 - 0.03
    base = mix(C(222, 178, 54), C(226, 128, 32), ss(0.30, 0.80, 0.6 * n2 + 0.4 * ripe))
    blush = ss(0.50, 0.70, ripe + 0.10 * (n2 - 0.5))
    col = mix(base, C(228, 68, 42), blush * 0.92)
    col = mix(col, C(166, 30, 44), ss(0.66, 0.84, ripe + 0.08 * (n2 - 0.5)) * 0.70)
    green = ss(0.44, 0.27, ripe + 0.10 * (n2 - 0.5))
    col = mix(col, C(156, 176, 58), green * 0.85)
    col = mix(col, C(80, 128, 44), ss(0.30, 0.16, ripe + 0.06 * (n2 - 0.5)) * 0.85)
    col = col * (0.95 + 0.10 * n3)[..., None]
    # lenticels: small pale dots, a little bigger and brighter on the red
    wp = WrapPainter(N, 16)
    s = N / 2048.0
    for _ in range(int(N * N / 640)):
        x, y = rng.random() * N, rng.random() * N
        r = rng.uniform(1.6, 3.4) * s
        cv2.circle(wp.m, wp.xy(x, y), max(1, int(round(r * 16))), 1.0, -1, cv2.LINE_AA, shift=4)
    dots = _wrap_blur(wp.fold(), 0.5 * s)
    lent = mix(np.broadcast_to(C(255, 240, 172), col.shape), np.broadcast_to(C(255, 224, 150), col.shape), blush)
    col = mix(col, lent, dots * (0.32 + 0.45 * ss(0.3, 0.8, blush)))
    hgt = 0.55 * n2 + 0.15 * n3 + 0.45 * dots
    cover = np.zeros((N, N), F)
    if sticker_rgba is not None:
        # one 7K sticker per tile, about 45 cm wide, near the middle of the tile (so it lands on a piece of the path)
        _paste_sticker(col, cover, sticker_rgba, 0.53 * N, 0.47 * N, 0.09 * N, -9.0)
    rough = 0.33 + 0.08 * n3 + (0.62 - 0.33) * cover
    hgt = hgt * (1 - cover) + 0.05 * cover
    return np.clip(col, 0, 1).astype(F), hgt.astype(F), rough.astype(F), cover


# ---- version "galho": old mango bark ------------------------------------------------------------------------------
BARK_PLATE = [(0.0, (70, 50, 36)), (0.35, (98, 72, 51)), (0.70, (124, 94, 66)), (1.0, (150, 117, 84))]
FISSURE = (30, 21, 15)
LICHEN = [(0.0, (112, 124, 84)), (1.0, (160, 168, 124))]


def bark_tile(N: int = 2048, seed: int = 43, rot: bool = True):
    """Old mango bark. Returns (colour (N, N, 3) 0..1, height (N, N), roughness (N, N), rot coverage (N, N)).

    Long plates (a seamless Voronoi stretched along the branch, y) split by deep furrows that run along the branch;
    the breaks across it are thinner and some are missing, as on real bark. Each plate has its own tone, the bark is
    darker down into the furrows and carries fine cracks, so it reads in 3D even before the light."""
    rng = np.random.default_rng(seed)
    s = N / 2048.0
    yy, xx = np.mgrid[0:N, 0:N].astype(F)
    stretch = 4.2
    pts = rng.random((120, 2)) * np.array([N, N], F)
    box = np.array([N, N / stretch], np.float64)
    tree = cKDTree(pts / np.array([1.0, stretch]) % box, boxsize=box)
    jx = (pfbm(N, N, rng, (16, 6), 3) - 0.5) * 46 * s
    jy = (pfbm(N, N, rng, (16, 6), 3) - 0.5) * 90 * s
    q = np.stack([(xx + jx) % N, ((yy + jy) % N) / stretch], -1).reshape(-1, 2).astype(np.float64) % box
    d, idx = tree.query(q, k=2, workers=-1)
    edge = ((d[:, 1] - d[:, 0]).reshape(N, N)).astype(F)  # distance to the nearest plate border (stretched px)
    i0, i1 = idx[:, 0].reshape(N, N), idx[:, 1].reshape(N, N)
    dv = pts[i1] - pts[i0]
    dv = (dv + N / 2) % N - N / 2
    across = (np.abs(dv[..., 1]) > np.abs(dv[..., 0]) * 1.2).astype(F)  # border between plates above each other
    crack_noise = pfbm(N, N, rng, (24, 12), 3)
    keep = 1 - across * ss(0.42, 0.58, pfbm(N, N, rng, (10, 3), 3))  # some breaks across the branch vanish
    width = 15.0 * s * (1 - 0.55 * across) * (0.55 + 0.9 * crack_noise)
    fiss = (1 - ss(0.0, 1.0, edge / np.maximum(width, 1e-3))) * keep
    core = (1 - ss(0.0, 0.45, edge / np.maximum(width, 1e-3))) * keep
    plate_h = 1 - (1 - ss(0.0, 46.0 * s, edge) ** 0.6) * keep
    tones = rng.random(len(pts)).astype(F)
    tone = tones[i0] + (tones[i1] - tones[i0]) * 0.5 * (1 - ss(0.0, 40.0 * s, edge))  # no seam where a break is missing
    grain = pfbm(N, N, rng, (10, 70), 3)
    ridges = 1 - np.abs(2 * grain - 1)
    micro = 1 - np.abs(2 * pfbm(N, N, rng, (7, 44), 3) - 1)
    micro = ss(0.90, 0.985, micro) * (1 - fiss) * ss(0.35, 0.6, pfbm(N, N, rng, (12, 8), 2))  # fine cracks
    fine = pfbm(N, N, rng, (80, 60), 2)
    big = pfbm(N, N, rng, (3, 3), 3)
    hgt = 0.9 * plate_h + 0.14 * ridges + 0.06 * fine - 0.45 * core - 0.12 * micro
    slope = (np.roll(plate_h, -1, 0) - np.roll(plate_h, 1, 0)) * 0.5 * (46.0 * s)  # > 0 faces up the tile
    lightish = np.clip(0.5 + 0.8 * slope, 0, 1)
    t = np.clip(0.42 + 0.50 * (tone - 0.5) + 0.22 * (ridges - 0.5) + 0.22 * (big - 0.5) + 0.22 * (lightish - 0.5),
                0, 1)
    col = ramp(t, BARK_PLATE)
    col = col * (0.62 + 0.38 * ss(0.0, 30.0 * s, edge + (1 - keep) * 60.0 * s))[..., None]  # darker into the furrows
    col = mix(col, C(*FISSURE), fiss * 0.95)
    col = mix(col, C(46, 32, 23), micro * 0.55)
    # lichen: a few sage-green patches on the plates, speckled at the edge
    lmask = ss(0.71, 0.76, pfbm(N, N, rng, (9, 7), 4) + 0.14 * (pfbm(N, N, rng, (60, 45), 2) - 0.5))
    lmask = lmask * (1 - fiss) * ss(0.5, 0.9, plate_h)
    lich = ramp(pfbm(N, N, rng, (50, 40), 2), LICHEN)
    col = mix(col, lich, lmask * 0.80)
    hgt = hgt + 0.10 * lmask
    rough = 0.80 + 0.12 * fiss + 0.04 * lmask
    cover = np.zeros((N, N), F)
    if rot:
        c, zone, halo = white_rot(N, rng, fiss)
        c = c * 0.75  # only a little: "sem exagerar"
        col = mix(col, C(150, 142, 128), halo * 0.22)
        col = mix(col, C(40, 28, 20), zone * 0.30)
        white = mix(np.broadcast_to(C(208, 212, 196), col.shape), np.broadcast_to(C(232, 230, 218), col.shape),
                    ss(0.25, 0.75, c))
        col = mix(col, white, c)
        hgt = hgt + 0.25 * c
        rough = rough + (0.94 - rough) * c
        cover = c
    return np.clip(col, 0, 1).astype(F), hgt.astype(F), np.clip(rough, 0, 1).astype(F), cover


# ---- the stain on the floor (projected decal) ---------------------------------------------------------------------
def decal_from_tile(col, hgt, rough, N: int = 1024, seed: int = 7, span: float = 0.5):
    """The surface on a lobed, soft-edged patch for the projected decal. span = how much of the tile the decal square
    shows (a decal is a couple of metres, the tile 5 m). Returns (rgba uint8 straight alpha, NormalRoughness uint8)."""
    rng = np.random.default_rng(seed)
    T = col.shape[0]
    crop = int(T * span)
    c = cv2.resize(col[:crop, :crop], (N, N), interpolation=cv2.INTER_AREA)
    h = cv2.resize(hgt[:crop, :crop], (N, N), interpolation=cv2.INTER_AREA)
    r = cv2.resize(rough[:crop, :crop], (N, N), interpolation=cv2.INTER_AREA)
    yy, xx = (np.mgrid[0:N, 0:N].astype(F) + 0.5) / N
    sdf = np.full((N, N), -1.0, F)
    for k in range(7):
        ang = k / 7 * 2 * math.pi + rng.uniform(-0.3, 0.3)
        rr = rng.uniform(0.10, 0.20) if k else 0.0
        cx, cy = 0.5 + rr * math.cos(ang), 0.5 + rr * math.sin(ang)
        rad = rng.uniform(0.20, 0.27)
        sdf = np.maximum(sdf, rad - np.hypot(xx - cx, yy - cy))
    sdf = sdf + 0.025 * (pfbm(N, N, rng, (9, 9), 3) - 0.5)
    sdf = np.minimum(sdf, 0.47 - np.maximum(np.abs(xx - 0.5), np.abs(yy - 0.5)))  # never reaches the square's edge
    alpha = ss(0.0, 0.035, sdf)
    rim = ss(0.06, 0.0, sdf) * alpha  # a darker rim, like the edge of a peel lying on the floor
    c = c * (1 - 0.30 * rim[..., None])
    rgba = np.dstack([np.clip(c, 0, 1), alpha])
    nrm = hemioct_normal_roughness(h * alpha + 0.25 * alpha, r, 4.0)
    return np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), nrm


# ---- everything for one version -----------------------------------------------------------------------------------
def floor(kind: str, sticker_path: str | None = None, N: int = 2048) -> dict:
    """{'color': RGBA uint8 (alpha 0: no metalness), 'normal': NormalRoughness uint8, 'decal': RGBA uint8,
    'decal_normal': NormalRoughness uint8, 'cover': rot/sticker coverage, 'kind': kind, and for previews the tile's
    'height' and 'rough'}."""
    if kind not in KINDS:
        raise ValueError(f"SKILL2_FLOOR must be one of {KINDS}, not {kind!r}")
    if kind == "casca":
        st = None
        if sticker_path:
            st = np.asarray(Image.open(sticker_path).convert("RGBA")).astype(F) / 255.0
        col, hgt, rough, cover = skin_tile(N, sticker_rgba=st)
        strength = 2.2
    else:
        col, hgt, rough, cover = bark_tile(N)
        strength = 5.5
    tile = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba = np.dstack([tile, np.zeros(tile.shape[:2], np.uint8)])
    decal, decal_n = decal_from_tile(col, hgt, rough)
    return {"kind": kind, "color": rgba, "normal": hemioct_normal_roughness(hgt, rough, strength), "decal": decal,
            "decal_normal": decal_n, "cover": cover, "height": hgt, "rough": rough}
