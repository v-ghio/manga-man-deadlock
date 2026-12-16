"""High-precision 8x supersampled vector/SDF generator for Homem Manga HUD ability icons.

All 4 Deadlock HUD ability icons are 137x137 RGBA images where:
- Every visible pixel MUST have RGB = (255, 255, 255) (Panorama tints via Alpha only).
- Multi-tier Alpha provides Valve-authentic depth:
    * Alpha = 255: bold primary silhouettes
    * Alpha = 135..160: translucent secondary layers (juice puddle, trailing branches, toxic spore cloud, dome interior)
    * Alpha = 0: razor-sharp negative-space cutouts (>= 3px at 137x137, i.e., >= 24px at 1096x1096)
"""

from __future__ import annotations

import math
import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

SZ = 1096  # 8x supersampling of 137x137
OUT_SZ = 137

VANILLA_ICE_PATH_PNG = os.path.join(
    config.DEC_DIR, "panorama", "images", "hud", "abilities", "kelvin", "ice_path_psd.png"
)


# ---------------------------------------------------------------------------
# Vector Geometry & Anti-Aliased Canvas Helpers (1096x1096)
# ---------------------------------------------------------------------------

def cubic_bezier(p0, p1, p2, p3, n: int = 72) -> np.ndarray:
    """Sample a cubic Bezier curve from p0..p3 into (n, 2) float32 points."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    mt = 1.0 - t
    p0a, p1a, p2a, p3a = (np.asarray(p, dtype=np.float32) for p in (p0, p1, p2, p3))
    return (mt ** 3) * p0a + 3.0 * (mt ** 2) * t * p1a + 3.0 * mt * (t ** 2) * p2a + (t ** 3) * p3a


def bezier_loop(segments: list[tuple], n_per_seg: int = 64) -> np.ndarray:
    """Concatenate closed cubic Bezier segments [(p0, p1, p2, p3), ...] into an int32 polygon."""
    pts = [cubic_bezier(*seg, n=n_per_seg)[:-1] for seg in segments]
    arr = np.vstack(pts)
    return np.round(arr).astype(np.int32)


def bezier_chain(segments: list[tuple], n_per_seg: int = 64) -> np.ndarray:
    """Concatenate open cubic Bezier segments [(p0, p1, p2, p3), ...] into float32 polyline."""
    pts = [cubic_bezier(*seg, n=n_per_seg)[:-1] for seg in segments]
    pts.append(np.asarray(segments[-1][3], dtype=np.float32)[None, :])
    return np.vstack(pts)


def polyline_normals(pts: np.ndarray) -> np.ndarray:
    """Compute smooth unit normals along a (N, 2) polyline."""
    tangents = np.zeros_like(pts, dtype=np.float32)
    tangents[1:-1] = pts[2:] - pts[:-2]
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-6)
    tangents /= norms
    return np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)


def tapered_ribbon_poly(
    pts: np.ndarray,
    widths: np.ndarray | list[float],
    cap_start: bool = False,
    cap_end: bool = False,
) -> np.ndarray:
    """Build a smooth tapered ribbon polygon along polyline pts with half-widths."""
    w_arr = np.interp(
        np.linspace(0.0, 1.0, len(pts)),
        np.linspace(0.0, 1.0, len(widths)),
        np.asarray(widths, dtype=np.float32),
    )[:, None] * 0.5
    nrm = polyline_normals(pts)
    left = pts + nrm * w_arr
    right = pts - nrm * w_arr

    parts = [left]
    if cap_end and w_arr[-1, 0] > 1.0:
        ang0 = math.atan2(nrm[-1, 1], nrm[-1, 0])
        angs = np.linspace(ang0, ang0 - math.pi, 18)
        r = w_arr[-1, 0]
        cap = pts[-1] + np.stack([np.cos(angs), np.sin(angs)], axis=1) * r
        parts.append(cap[1:-1])
    parts.append(right[::-1])
    if cap_start and w_arr[0, 0] > 1.0:
        ang0 = math.atan2(-nrm[0, 1], -nrm[0, 0])
        angs = np.linspace(ang0, ang0 - math.pi, 18)
        r = w_arr[0, 0]
        cap = pts[0] + np.stack([np.cos(angs), np.sin(angs)], axis=1) * r
        parts.append(cap[1:-1])

    poly = np.vstack(parts)
    return np.round(poly).astype(np.int32)


def new_mask() -> np.ndarray:
    return np.zeros((SZ, SZ), dtype=np.uint8)


def fill_poly(mask: np.ndarray, poly: np.ndarray, val: int = 255) -> None:
    cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], int(val), lineType=cv2.LINE_AA)


def fill_circle(mask: np.ndarray, cx: float, cy: float, r: float, val: int = 255) -> None:
    cv2.circle(mask, (int(round(cx)), int(round(cy))), int(round(r)), int(val), thickness=-1, lineType=cv2.LINE_AA)


def fill_ellipse(mask: np.ndarray, cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0, val: int = 255) -> None:
    cv2.ellipse(
        mask,
        (int(round(cx)), int(round(cy))),
        (int(round(rx)), int(round(ry))),
        float(angle_deg),
        0.0,
        360.0,
        int(val),
        thickness=-1,
        lineType=cv2.LINE_AA,
    )


def stroke_ribbon(mask: np.ndarray, pts: np.ndarray, widths: list[float], cap_start: bool = True, cap_end: bool = True, val: int = 255) -> None:
    poly = tapered_ribbon_poly(pts, widths, cap_start=cap_start, cap_end=cap_end)
    fill_poly(mask, poly, val=val)


def rotate_pts(pts: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rel = pts.astype(np.float32) - np.array([cx, cy], dtype=np.float32)
    rx = rel[:, 0] * c - rel[:, 1] * s + cx
    ry = rel[:, 0] * s + rel[:, 1] * c + cy
    return np.stack([rx, ry], axis=1)


def mango_body_poly(cx: float, cy: float, w: float, h: float, angle_deg: float = 0.0) -> np.ndarray:
    """Create a classic plump S-curved tropical mango silhouette centered near (cx, cy)."""
    segs_norm = [
        ((0.04, -0.47), (0.36, -0.50), (0.50, -0.22), (0.44, 0.08)),
        ((0.44, 0.08), (0.38, 0.36), (0.10, 0.52), (-0.18, 0.48)),
        ((-0.18, 0.48), (-0.36, 0.44), (-0.30, 0.24), (-0.38, 0.06)),
        ((-0.38, 0.06), (-0.48, -0.18), (-0.30, -0.45), (0.04, -0.47)),
    ]
    scaled = [
        tuple((cx + p[0] * w, cy + p[1] * h) for p in seg)
        for seg in segs_norm
    ]
    pts = bezier_chain(scaled, n_per_seg=48)[:-1]
    if abs(angle_deg) > 1e-3:
        pts = rotate_pts(pts, cx, cy, angle_deg)
    return np.round(pts).astype(np.int32)


def draw_mango_leaf(
    mask: np.ndarray,
    cut_mask: np.ndarray | None,
    base_xy: tuple[float, float],
    tip_xy: tuple[float, float],
    max_width: float,
    curve_bend: float = 0.16,
    midrib_width: float = 28.0,
    val: int = 255,
) -> None:
    """Draw a sleek lance-shaped mango leaf from base_xy to tip_xy with optional negative-space midrib cutout."""
    bx, by = base_xy
    tx, ty = tip_xy
    dx, dy = tx - bx, ty - by
    L = math.hypot(dx, dy)
    if L < 1.0:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    def pt(s: float, off: float) -> tuple[float, float]:
        bend = math.sin(s * math.pi) * curve_bend * L
        return (bx + ux * (s * L) + nx * (off + bend), by + uy * (s * L) + ny * (off + bend))

    hw = max_width * 0.5
    seg_top = [(pt(0.0, 0.0), pt(0.20, hw * 1.15), pt(0.55, hw * 0.95), pt(1.0, 0.0))]
    seg_bot = [(pt(1.0, 0.0), pt(0.58, -hw * 0.85), pt(0.22, -hw * 1.05), pt(0.0, 0.0))]
    fill_poly(mask, bezier_loop(seg_top + seg_bot, n_per_seg=48), val=val)

    if cut_mask is not None and midrib_width > 0:
        mid_pts = bezier_chain([(pt(0.10, 0.0), pt(0.35, 0.0), pt(0.65, 0.0), pt(0.84, 0.0))], n_per_seg=40)
        stroke_ribbon(
            cut_mask,
            mid_pts,
            [midrib_width * 0.85, midrib_width, midrib_width * 0.72, midrib_width * 0.35],
            cap_start=True,
            cap_end=True,
            val=255,
        )


def draw_droplet(mask: np.ndarray, base_xy: tuple[float, float], tip_xy: tuple[float, float], radius: float, val: int = 255) -> None:
    """Draw a smooth teardrop droplet with round head at base_xy and pointed tail at tip_xy."""
    bx, by = base_xy
    tx, ty = tip_xy
    dx, dy = tx - bx, ty - by
    L = math.hypot(dx, dy)
    if L < 1.0:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    def p(s: float, w: float) -> tuple[float, float]:
        return (bx + ux * (s * L) + nx * w, by + uy * (s * L) + ny * w)

    r = radius
    segs = [
        (p(-r / L, 0.0), p(-r / L, r * 0.85), p(0.22, r * 1.15), p(1.0, 0.0)),
        (p(1.0, 0.0), p(0.22, -r * 1.15), p(-r / L, -r * 0.85), p(-r / L, 0.0)),
    ]
    fill_poly(mask, bezier_loop(segs, n_per_seg=36), val=val)


def composite_alpha_layers(layers: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Composite [(mask_u8, target_alpha_0_255), ...] over a float32 canvas using max-coverage blend."""
    canvas = np.zeros((SZ, SZ), dtype=np.float32)
    for mask, alpha_lvl in layers:
        cov = mask.astype(np.float32) / 255.0
        canvas = np.maximum(canvas, cov * float(alpha_lvl))
    return np.clip(canvas, 0.0, 255.0)


def apply_cutout(alpha_canvas: np.ndarray, cut_mask: np.ndarray) -> np.ndarray:
    """Punch smooth anti-aliased negative-space cutouts (Alpha=0) from alpha_canvas."""
    keep = 1.0 - (cut_mask.astype(np.float32) / 255.0)
    return alpha_canvas * np.clip(keep, 0.0, 1.0)


def finalize_icon(alpha_canvas: np.ndarray) -> Image.Image:
    """Downscale 1096x1096 alpha to 137x137 with LANCZOS and enforce RGB=(255,255,255) on all visible pixels."""
    a_hi = Image.fromarray(np.round(np.clip(alpha_canvas, 0.0, 255.0)).astype(np.uint8), mode="L")
    a_lo = np.asarray(a_hi.resize((OUT_SZ, OUT_SZ), Image.Resampling.LANCZOS), dtype=np.uint8)
    a_lo = np.where(a_lo < 2, 0, a_lo).astype(np.uint8)

    rgba = np.zeros((OUT_SZ, OUT_SZ, 4), dtype=np.uint8)
    nz = a_lo > 0
    rgba[nz, 0] = 255
    rgba[nz, 1] = 255
    rgba[nz, 2] = 255
    rgba[nz, 3] = a_lo[nz]
    return Image.fromarray(rgba, mode="RGBA")


# ---------------------------------------------------------------------------
# Icon 1: freezing_grenade_psd — Bola de Manga que explode em Suco
# ---------------------------------------------------------------------------

def build_icon_1_mango_grenade() -> Image.Image:
    puddle_mask = new_mask()
    splash_mask = new_mask()
    mango_mask = new_mask()
    cut_mask = new_mask()

    # 1. Translucent juice splash puddle & shockwave ring beneath impact (Alpha = 140)
    puddle_poly = bezier_loop([
        ((155, 765), (140, 885), (315, 968), (545, 966)),
        ((545, 966), (785, 964), (950, 885), (940, 765)),
        ((940, 765), (932, 695), (840, 682), (775, 718)),
        ((775, 718), (685, 768), (425, 772), (310, 725)),
        ((310, 725), (240, 695), (165, 708), (155, 765)),
    ], n_per_seg=48)
    fill_poly(puddle_mask, puddle_poly)

    # Secondary splash mist arc around upper-left burst
    ring_pts = bezier_chain([
        ((172, 575), (105, 435), (132, 265), (265, 175)),
    ], n_per_seg=48)
    stroke_ribbon(puddle_mask, ring_pts, [16, 30, 26, 12], cap_start=True, cap_end=True)

    # 2. Dramatic fluid crown splash waves erupting from impact (Alpha = 255)
    crown_waves = [
        # Upper-left sweeping wave with curled liquid crest
        [
            ((360, 650), (260, 560), (210, 405), (138, 288)),
            ((138, 288), (185, 305), (235, 355), (275, 425)),
            ((275, 425), (325, 510), (370, 585), (400, 635)),
            ((400, 635), (382, 645), (370, 648), (360, 650)),
        ],
        # Mid-left cupped juice flare
        [
            ((365, 710), (235, 670), (145, 588), (78, 505)),
            ((78, 505), (165, 515), (245, 558), (330, 615)),
            ((330, 615), (360, 638), (375, 680), (365, 710)),
        ],
        # Lower-left curling splash lip
        [
            ((425, 770), (285, 800), (165, 775), (96, 725)),
            ((96, 725), (175, 708), (260, 718), (355, 722)),
            ((355, 722), (395, 724), (415, 745), (425, 770)),
        ],
        # Bottom-right curling splash crown wave
        [
            ((490, 775), (615, 858), (792, 832), (908, 702)),
            ((908, 702), (838, 742), (748, 760), (650, 732)),
            ((650, 732), (585, 715), (528, 742), (490, 775)),
        ],
        # Far-right energetic splash wave
        [
            ((768, 718), (875, 668), (948, 585), (985, 492)),
            ((985, 492), (912, 548), (848, 608), (748, 648)),
            ((748, 648), (755, 685), (762, 704), (768, 718)),
        ],
    ]
    for segs in crown_waves:
        fill_poly(splash_mask, bezier_loop(segs, n_per_seg=42))

    # Rounded splash crest blobs & flying juice droplets
    fill_circle(splash_mask, 145, 298, 22)
    fill_circle(splash_mask, 90, 512, 20)
    fill_circle(splash_mask, 976, 504, 20)

    droplets = [
        ((322, 205), (242, 108), 30),
        ((172, 415), (78, 355), 25),
        ((150, 628), (58, 628), 24),
        ((288, 868), (195, 922), 26),
        ((956, 410), (1025, 342), 24),
        ((882, 838), (960, 892), 24),
    ]
    for base_xy, tip_xy, rad in droplets:
        draw_droplet(splash_mask, base_xy, tip_xy, rad)

    # 3. Bold tilted S-curved Mango projectile (Alpha = 255)
    mcx, mcy = 578.0, 452.0
    m_poly = mango_body_poly(mcx, mcy, w=410.0, h=485.0, angle_deg=26.0)
    fill_poly(mango_mask, m_poly)

    # Negative-space separation moat around mango where it meets splash crown
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (69, 69))
    mango_halo = cv2.dilate(mango_mask, dil_kernel)

    # Glossy highlight crescent cutout WELL INSIDE upper-left cheek of mango (zero edge clipping!)
    shine_pts = bezier_chain([
        ((522, 318), (478, 382), (470, 472), (500, 545)),
    ], n_per_seg=48)
    stroke_ribbon(cut_mask, shine_pts, [16, 36, 32, 14], cap_start=True, cap_end=True)
    fill_circle(cut_mask, 566, 275, 16)

    # Curved woody stem ("cabo") rising from top dimple
    stem_pts = bezier_chain([
        ((668, 240), (694, 172), (735, 120), (788, 88)),
    ], n_per_seg=40)
    stroke_ribbon(mango_mask, stem_pts, [44, 34, 28, 22], cap_start=True, cap_end=True)

    # Bold lance-shaped mango leaf sweeping right with crisp midrib cutout
    draw_mango_leaf(
        mango_mask,
        cut_mask,
        base_xy=(712, 204),
        tip_xy=(1008, 208),
        max_width=146.0,
        curve_bend=-0.18,
        midrib_width=30.0,
    )

    # Clean negative-space notch separating leaf base from mango shoulder
    notch_pts = bezier_chain([((696, 224), (728, 248), (754, 276), (768, 304))], n_per_seg=24)
    stroke_ribbon(cut_mask, notch_pts, [24, 26, 22], cap_start=True, cap_end=True)

    splash_clean = cv2.bitwise_and(splash_mask, cv2.bitwise_not(mango_halo))
    puddle_clean = cv2.bitwise_and(puddle_mask, cv2.bitwise_not(mango_halo))

    alpha = composite_alpha_layers([
        (puddle_clean, 140.0),
        (splash_clean, 255.0),
        (mango_mask, 255.0),
    ])
    alpha = apply_cutout(alpha, cut_mask)
    return finalize_icon(alpha)


# ---------------------------------------------------------------------------
# Icon 2: ice_path_psd — Caminho de Galhos de Mangueira
# ---------------------------------------------------------------------------

def extract_kelvin_sprinting_silhouette() -> np.ndarray:
    """Extract Kelvin's sprinting silhouette (no snowflakes, no ice blocks) and upscale cleanly to 1096x1096."""
    im = Image.open(VANILLA_ICE_PATH_PNG).convert("RGBA")
    a = np.asarray(im)[..., 3]
    mask = (a > 20).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    keep = np.zeros_like(a, dtype=np.float32)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if y >= 110:
            continue
        if area > 2000:
            keep[labels == i] = a[labels == i]
        elif (75 <= x <= 112) and (15 <= y <= 52) and area > 350:
            keep[labels == i] = a[labels == i]
        elif (102 <= x <= 136) and (20 <= y <= 60) and area > 350:
            keep[labels == i] = a[labels == i]

    # Shift slightly upward (-8px at 137x137) and right (+2px) so branch bridge + hanging mango sit cleanly inside circle
    M = np.float32([[1, 0, 2.0], [0, 1, -8.0]])
    shifted = cv2.warpAffine(keep, M, (OUT_SZ, OUT_SZ), flags=cv2.INTER_CUBIC, borderValue=0.0)

    up = cv2.resize(shifted, (SZ, SZ), interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (9, 9), 2.2)
    clean = np.clip((up - 108.0) / 40.0, 0.0, 1.0) * 255.0
    return np.round(clean).astype(np.uint8)


def build_icon_2_branch_path() -> Image.Image:
    hero_mask = extract_kelvin_sprinting_silhouette()
    main_branch = new_mask()
    sec_branch = new_mask()
    cut_mask = new_mask()

    # 1. Intertwined secondary gnarled root/branch weaving beneath & behind main branch (Alpha = 155)
    sec_pts = bezier_chain([
        ((68, 860), (235, 935), (415, 765), (605, 860)),
        ((605, 860), (758, 938), (898, 875), (1012, 795)),
    ], n_per_seg=48)
    stroke_ribbon(sec_branch, sec_pts, [24, 48, 56, 46, 36, 26, 16], cap_start=True, cap_end=True)

    sec_fork_l = bezier_chain([
        ((240, 872), (178, 920), (125, 950), (72, 960)),
    ], n_per_seg=32)
    stroke_ribbon(sec_branch, sec_fork_l, [34, 26, 18, 12], cap_start=True, cap_end=True)

    # Trailing mango leaves sweeping behind Kelvin (replacing vanilla snowflakes on top-left!)
    draw_mango_leaf(sec_branch, cut_mask, (242, 280), (62, 205), max_width=94.0, curve_bend=0.16, midrib_width=28.0)
    draw_mango_leaf(sec_branch, cut_mask, (295, 435), (112, 420), max_width=84.0, curve_bend=-0.14, midrib_width=26.0)
    draw_mango_leaf(sec_branch, cut_mask, (432, 155), (312, 52), max_width=80.0, curve_bend=0.15, midrib_width=26.0)

    # Secondary branch leaves tucked inside the circle
    draw_mango_leaf(sec_branch, cut_mask, (355, 868), (242, 965), max_width=92.0, curve_bend=0.14, midrib_width=26.0)
    draw_mango_leaf(sec_branch, cut_mask, (745, 882), (835, 972), max_width=84.0, curve_bend=-0.14, midrib_width=26.0)

    # 2. Sweeping organic main mango-tree branch bridge under Kelvin's feet (Alpha = 255)
    main_pts = bezier_chain([
        ((62, 815), (275, 765), (515, 862), (765, 800)),
        ((765, 800), (875, 772), (960, 720), (1035, 670)),
    ], n_per_seg=48)
    stroke_ribbon(main_branch, main_pts, [28, 70, 78, 68, 58, 42, 22], cap_start=True, cap_end=True)

    # Gnarled root/twig forks sprouting off main branch
    fork_l = bezier_chain([((185, 805), (125, 755), (85, 710), (55, 660))], n_per_seg=28)
    stroke_ribbon(main_branch, fork_l, [38, 28, 18, 10], cap_start=True, cap_end=True)

    fork_r = bezier_chain([((835, 782), (915, 795), (975, 820), (1022, 858))], n_per_seg=28)
    stroke_ribbon(main_branch, fork_r, [36, 28, 20, 12], cap_start=True, cap_end=True)

    # Negative-space separation moat around main_branch where sec_branch crosses under it
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (53, 53))
    main_halo = cv2.dilate(main_branch, dil_k)
    sec_branch = cv2.bitwise_and(sec_branch, cv2.bitwise_not(main_halo))

    # Sprouting bold lance-shaped mango leaves (Alpha = 255) along the main branch
    draw_mango_leaf(main_branch, cut_mask, (150, 795), (42, 892), max_width=88.0, curve_bend=-0.16, midrib_width=26.0)
    draw_mango_leaf(main_branch, cut_mask, (595, 828), (495, 955), max_width=90.0, curve_bend=0.14, midrib_width=26.0)
    draw_mango_leaf(main_branch, cut_mask, (932, 732), (1055, 602), max_width=88.0, curve_bend=-0.16, midrib_width=26.0)

    # Hanging mini-mango dangling cleanly to the right of the [2] badge (inside HUD circle!)
    stem_pts = bezier_chain([((832, 786), (842, 818), (846, 840), (844, 858))], n_per_seg=20)
    stroke_ribbon(main_branch, stem_pts, [18, 16, 15], cap_start=True, cap_end=True)
    mini_mango = mango_body_poly(842.0, 922.0, w=128.0, h=152.0, angle_deg=16.0)
    fill_poly(main_branch, mini_mango)
    mini_shine = bezier_chain([((812, 885), (802, 912), (805, 938), (820, 956))], n_per_seg=20)
    stroke_ribbon(cut_mask, mini_shine, [12, 22, 14], cap_start=True, cap_end=True)

    # Breathing gap between hero's feet and main branch
    hero_halo = cv2.dilate(hero_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    main_branch = cv2.bitwise_and(main_branch, cv2.bitwise_not(hero_halo))
    sec_branch = cv2.bitwise_and(sec_branch, cv2.bitwise_not(hero_halo))

    alpha = composite_alpha_layers([
        (sec_branch, 155.0),
        (main_branch, 255.0),
        (hero_mask, 255.0),
    ])
    alpha = apply_cutout(alpha, cut_mask)
    return finalize_icon(alpha)


# ---------------------------------------------------------------------------
# Icon 3: ice_beam_psd — Raio de Mangas Podres com Fungos
# ---------------------------------------------------------------------------

def draw_mushroom(
    mask: np.ndarray,
    cut_mask: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    angle_deg: float,
    spots: bool = True,
) -> None:
    """Draw a stylized mushroom (cogumelo) with dome cap, crisp gill cutout, and curved stem."""
    cap_segs = [
        ((-1.0, 0.05), (-1.05, -0.78), (1.05, -0.78), (1.0, 0.05)),
        ((1.0, 0.05), (0.65, 0.22), (-0.65, 0.22), (-1.0, 0.05)),
    ]
    cap_pts = bezier_chain(cap_segs, n_per_seg=40)[:-1] * scale + np.array([cx, cy], dtype=np.float32)
    cap_pts = rotate_pts(cap_pts, cx, cy, angle_deg)
    fill_poly(mask, np.round(cap_pts).astype(np.int32))

    stem_local = bezier_chain([((0.0, 0.16), (-0.06, 0.55), (0.04, 0.88), (0.08, 1.15))], n_per_seg=32)
    stem_pts = stem_local * scale + np.array([cx, cy], dtype=np.float32)
    stem_pts = rotate_pts(stem_pts, cx, cy, angle_deg)
    stroke_ribbon(mask, stem_pts, [0.34 * scale, 0.30 * scale, 0.38 * scale, 0.44 * scale], cap_start=True, cap_end=True)

    gill_local = bezier_chain([((-0.78, 0.16), (-0.25, 0.26), (0.25, 0.26), (0.78, 0.16))], n_per_seg=28)
    gill_pts = gill_local * scale + np.array([cx, cy], dtype=np.float32)
    gill_pts = rotate_pts(gill_pts, cx, cy, angle_deg)
    gill_w = max(26.0, 0.22 * scale)
    stroke_ribbon(cut_mask, gill_pts, [gill_w * 0.7, gill_w, gill_w * 0.7], cap_start=True, cap_end=True)

    if spots:
        for sx, sy, sr in [(-0.42, -0.26, 0.17), (0.14, -0.40, 0.19), (0.50, -0.15, 0.14)]:
            sp = rotate_pts(np.array([[cx + sx * scale, cy + sy * scale]], dtype=np.float32), cx, cy, angle_deg)[0]
            fill_circle(cut_mask, sp[0], sp[1], max(16.0, sr * scale))


def build_icon_3_fungal_beam() -> Image.Image:
    cloud_mask = new_mask()
    beam_mask = new_mask()
    burst_mask = new_mask()
    cut_mask = new_mask()

    # 1. Translucent toxic spore cloud billowing behind beam & impact burst (Alpha = 135)
    cloud_blobs = [
        (680, 520, 295, 275, -10),
        (540, 405, 175, 145, 15),
        (825, 390, 170, 145, -20),
        (845, 650, 175, 145, 15),
        (545, 680, 165, 130, -10),
        (305, 535, 195, 115, 0),
        (135, 535, 155, 88, 0),
    ]
    for cx, cy, rx, ry, ang in cloud_blobs:
        fill_ellipse(cloud_mask, cx, cy, rx, ry, angle_deg=ang)

    # 2. Heavy pressurized fungal beam firing from left (x=0..520)
    core_pts = bezier_chain([((0, 512), (160, 512), (320, 510), (495, 502))], n_per_seg=40)
    stroke_ribbon(beam_mask, core_pts, [72, 76, 84, 92], cap_start=False, cap_end=True)

    sub_pts = bezier_chain([((0, 612), (140, 610), (280, 604), (455, 598))], n_per_seg=40)
    stroke_ribbon(beam_mask, sub_pts, [40, 42, 46, 50], cap_start=False, cap_end=True)

    # Twisting fungal hyphae/tendrils coiling organically around the beam
    tendril_1 = bezier_chain([
        ((18, 432), (115, 412), (165, 565), (255, 578)),
        ((255, 578), (335, 588), (375, 430), (470, 425)),
    ], n_per_seg=36)
    tendril_2 = bezier_chain([
        ((40, 682), (125, 675), (185, 432), (280, 432)),
        ((280, 432), (360, 432), (410, 645), (495, 645)),
    ], n_per_seg=36)

    t_mask = new_mask()
    stroke_ribbon(t_mask, tendril_1, [26, 30, 28, 32, 24], cap_start=True, cap_end=True)
    stroke_ribbon(t_mask, tendril_2, [22, 26, 26, 28, 22], cap_start=True, cap_end=True)
    t_halo = cv2.dilate(t_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))
    beam_mask = cv2.bitwise_and(beam_mask, cv2.bitwise_not(t_halo))
    beam_mask = cv2.bitwise_or(beam_mask, t_mask)

    # 3. Splattering bio-fungal burst on the right (x=420..1030, y=135..945)
    burst_poly = bezier_loop([
        ((415, 445), (370, 340), (425, 225), (485, 165)),
        ((485, 165), (505, 245), (535, 295), (595, 295)),
        ((595, 295), (665, 215), (765, 155), (860, 145)),
        ((860, 145), (845, 245), (835, 315), (875, 355)),
        ((875, 355), (955, 345), (1020, 415), (1040, 495)),
        ((1040, 495), (965, 530), (925, 575), (945, 645)),
        ((945, 645), (1005, 725), (965, 835), (885, 875)),
        ((885, 875), (815, 825), (765, 815), (725, 865)),
        ((725, 865), (675, 945), (555, 955), (485, 895)),
        ((485, 895), (495, 805), (475, 735), (415, 675)),
        ((415, 675), (445, 595), (445, 520), (415, 445)),
    ], n_per_seg=32)
    fill_poly(burst_mask, burst_poly)

    # 4. Negative-space cavity holding an unmistakable Melting / Oozing Rotten Mango!
    cavity_mask = new_mask()
    fill_ellipse(cavity_mask, 692, 540, 180, 216, angle_deg=14.0)
    # Staggered wavy ooze drip cutouts at bottom of cavity
    for dx, dy0, dy1, w in [(618, 665, 765, 36), (692, 695, 822, 42), (768, 650, 732, 32)]:
        drip_pts = bezier_chain([((dx, dy0), (dx - 8, (dy0 + dy1) * 0.5), (dx + 6, dy1 - 12), (dx, dy1))], n_per_seg=20)
        stroke_ribbon(cavity_mask, drip_pts, [w * 1.15, w * 0.88, w * 1.05], cap_start=True, cap_end=True)

    burst_mask = cv2.bitwise_and(burst_mask, cv2.bitwise_not(cavity_mask))
    cloud_mask = cv2.bitwise_and(cloud_mask, cv2.bitwise_not(cavity_mask))

    # Oozing/melting tilted rotten mango with curved stem + wilted leaf + organic rot crack (NOT two eyes!)
    rotten_mango = mango_body_poly(690.0, 515.0, w=232.0, h=274.0, angle_deg=26.0)
    fill_poly(burst_mask, rotten_mango)
    # Curved mango stem at top-right of rotten mango
    r_stem = bezier_chain([((740, 392), (758, 355), (782, 336), (805, 328))], n_per_seg=20)
    stroke_ribbon(burst_mask, r_stem, [24, 18, 14], cap_start=True, cap_end=True)
    # Wavy asymmetrical melting ooze drips hanging off the bottom
    for dx, dy0, dy1, w in [(624, 595, 745, 28), (692, 618, 800, 32), (760, 575, 712, 22)]:
        drip_pts = bezier_chain([((dx, dy0), (dx - 8, (dy0 + dy1) * 0.5), (dx + 6, dy1 - 8), (dx, dy1))], n_per_seg=20)
        stroke_ribbon(burst_mask, drip_pts, [w * 1.1, w * 0.70, w * 1.15], cap_start=True, cap_end=True)
    # Single jagged rotten bruise gash on lower-left cheek (reads as rot, never a face!)
    rot_gash = bezier_chain([((642, 468), (672, 495), (696, 535), (682, 572))], n_per_seg=24)
    stroke_ribbon(cut_mask, rot_gash, [14, 28, 22, 12], cap_start=True, cap_end=True)
    # Tiny glossy highlight dot at top-left shoulder
    fill_circle(cut_mask, 636, 422, 14)

    # 5. Distinct sprouting mushroom caps (fungos/cogumelos) around the burst!
    mush_mask = new_mask()
    mush_cut = new_mask()
    draw_mushroom(mush_mask, mush_cut, cx=860, cy=212, scale=128.0, angle_deg=28.0, spots=True)
    draw_mushroom(mush_mask, mush_cut, cx=452, cy=242, scale=96.0, angle_deg=-24.0, spots=True)
    draw_mushroom(mush_mask, mush_cut, cx=918, cy=772, scale=102.0, angle_deg=68.0, spots=True)

    mush_halo = cv2.dilate(mush_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    burst_mask = cv2.bitwise_and(burst_mask, cv2.bitwise_not(mush_halo))
    burst_mask = cv2.bitwise_or(burst_mask, mush_mask)
    cut_mask = cv2.bitwise_or(cut_mask, mush_cut)

    # 6. Floating spore dots & fungal droplets (Alpha = 255)
    spores = [
        (165, 285, 24), (255, 215, 18), (320, 320, 15),
        (145, 795, 22), (245, 845, 18), (350, 775, 16),
        (610, 130, 20), (985, 325, 18), (1010, 595, 20),
        (765, 955, 20), (415, 935, 16),
    ]
    for sx, sy, sr in spores:
        fill_circle(burst_mask, sx, sy, sr)

    alpha = composite_alpha_layers([
        (cloud_mask, 135.0),
        (beam_mask, 255.0),
        (burst_mask, 255.0),
    ])
    alpha = apply_cutout(alpha, cut_mask)
    return finalize_icon(alpha)


# ---------------------------------------------------------------------------
# Icon 4: frozen_shelter_psd — Ult: Manga Gigante
# ---------------------------------------------------------------------------

def mango_dome_poly(cx: float, base_y: float, top_y: float, half_w: float) -> np.ndarray:
    """Build a majestic Giant Mango Dome profile: broad mango dome top, organic curved hips tapering gracefully into the base."""
    h = base_y - top_y
    segs = [
        # Crown top -> plump right shoulder -> rounded mango belly curving subtly inward to base
        ((cx, top_y), (cx + half_w * 0.72, top_y), (cx + half_w * 1.08, top_y + h * 0.34), (cx + half_w * 0.98, top_y + h * 0.68)),
        ((cx + half_w * 0.98, top_y + h * 0.68), (cx + half_w * 0.90, base_y - h * 0.10), (cx + half_w * 0.74, base_y), (cx + half_w * 0.64, base_y)),
        # Flat protective base bottom
        ((cx + half_w * 0.64, base_y), (cx + half_w * 0.22, base_y), (cx - half_w * 0.22, base_y), (cx - half_w * 0.64, base_y)),
        # Left side with signature subtle mango S-curve -> plump upper-left mango cheek -> back to crown top
        ((cx - half_w * 0.64, base_y), (cx - half_w * 0.80, base_y), (cx - half_w * 0.82, top_y + h * 0.78), (cx - half_w * 0.94, top_y + h * 0.56)),
        ((cx - half_w * 0.94, top_y + h * 0.56), (cx - half_w * 1.08, top_y + h * 0.26), (cx - half_w * 0.72, top_y), (cx, top_y)),
    ]
    return bezier_loop(segs, n_per_seg=48)


def build_icon_4_giant_mango_dome() -> Image.Image:
    interior_mask = new_mask()
    outer_mask = new_mask()
    cut_mask = new_mask()

    cx = 548.0
    dome_top = 258.0
    dome_base = 880.0
    dome_hw = 382.0

    # 1. Giant Mango Dome outer contour (Alpha = 255) & translucent interior (Alpha = 138)
    outer_poly = mango_dome_poly(cx, dome_base, dome_top, dome_hw)
    inner_poly = mango_dome_poly(cx, dome_base - 56.0, dome_top + 62.0, dome_hw - 64.0)

    fill_poly(interior_mask, inner_poly)
    fill_poly(outer_mask, outer_poly)
    shell_hole = new_mask()
    fill_poly(shell_hole, inner_poly)
    outer_mask = cv2.bitwise_and(outer_mask, cv2.bitwise_not(shell_hole))

    # 2. Solid protective ground rim platform beneath the Giant Mango Dome (Alpha = 255)
    rim_poly = bezier_loop([
        ((245, 916), (445, 912), (650, 912), (851, 916)),
        ((851, 916), (892, 918), (906, 998), (856, 1002)),
        ((856, 1002), (650, 1006), (445, 1006), (240, 1002)),
        ((240, 1002), (190, 998), (204, 918), (245, 916)),
    ], n_per_seg=28)
    fill_poly(outer_mask, rim_poly)

    # 3. Thick curved woody stem ("cabo") + 3 clearly separated radiating mango leaves!
    stem_mask = new_mask()
    stem_pts = bezier_chain([
        ((cx - 8, 266), (cx - 12, 188), (cx - 32, 122), (cx - 72, 78)),
    ], n_per_seg=32)
    stroke_ribbon(stem_mask, stem_pts, [56, 46, 40, 32], cap_start=True, cap_end=True)

    # 3 radiating lance-shaped mango leaves fanned cleanly (left, upper-right, lower-right)
    leaves_mask = new_mask()
    draw_mango_leaf(
        leaves_mask, cut_mask,
        base_xy=(cx - 24, 240), tip_xy=(225, 152),
        max_width=126.0, curve_bend=-0.16, midrib_width=26.0,
    )
    draw_mango_leaf(
        leaves_mask, cut_mask,
        base_xy=(cx + 16, 232), tip_xy=(765, 76),
        max_width=112.0, curve_bend=-0.14, midrib_width=24.0,
    )
    draw_mango_leaf(
        leaves_mask, cut_mask,
        base_xy=(cx + 26, 244), tip_xy=(888, 178),
        max_width=118.0, curve_bend=0.16, midrib_width=26.0,
    )

    # Negative-space separation around the stem so it stands apart from the leaves cleanly
    stem_halo = cv2.dilate(stem_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    leaves_mask = cv2.bitwise_and(leaves_mask, cv2.bitwise_not(stem_halo))
    outer_mask = cv2.bitwise_or(outer_mask, leaves_mask)
    outer_mask = cv2.bitwise_or(outer_mask, stem_mask)

    # Clean notches separating leaves from dome shoulders
    notch_l = bezier_chain([((465, 244), (405, 232), (355, 230), (315, 236))], n_per_seg=20)
    notch_r = bezier_chain([((632, 244), (692, 232), (742, 230), (782, 236))], n_per_seg=20)
    stroke_ribbon(cut_mask, notch_l, [24, 26, 22], cap_start=True, cap_end=True)
    stroke_ribbon(cut_mask, notch_r, [24, 26, 22], cap_start=True, cap_end=True)

    # 4. Inner dome glossy shine arc (Alpha=255 crescent inside upper-left) + upper-right rim gleam
    shine_pts = bezier_chain([
        ((318, 402), (278, 478), (272, 572), (298, 650)),
    ], n_per_seg=36)
    stroke_ribbon(outer_mask, shine_pts, [16, 32, 28, 14], cap_start=True, cap_end=True)

    rim_gleam = bezier_chain([
        ((695, 330), (766, 370), (812, 434), (832, 498)),
    ], n_per_seg=32)
    stroke_ribbon(cut_mask, rim_gleam, [14, 28, 24, 12], cap_start=True, cap_end=True)

    # 5. Subtle varied mango-skin lenticel speckles inside dome + crisp aura dots around dome ("bolinhas ao redor")
    inner_speckles = [
        (438, 405, 19), (568, 376, 16), (698, 432, 20),
        (382, 532, 16), (512, 498, 22), (645, 536, 18), (772, 570, 16),
        (432, 672, 20), (572, 655, 18), (702, 700, 18),
        (372, 768, 15), (512, 772, 17), (654, 778, 15), (774, 760, 15),
    ]
    for sx, sy, sr in inner_speckles:
        fill_circle(cut_mask, sx, sy, sr)

    outer_dots = [
        (130, 445, 20), (110, 585, 24), (134, 725, 19),
        (966, 445, 20), (986, 585, 24), (962, 725, 19),
        (206, 298, 18), (890, 298, 18),
    ]
    for sx, sy, sr in outer_dots:
        fill_circle(outer_mask, sx, sy, sr)

    alpha = composite_alpha_layers([
        (interior_mask, 138.0),
        (outer_mask, 255.0),
    ])
    alpha = apply_cutout(alpha, cut_mask)
    return finalize_icon(alpha)


def draw_ability_icons() -> dict[str, Image.Image]:
    """Build all 4 137x137 Deadlock HUD ability icons."""
    return {
        "freezing_grenade_psd.vtex_c": build_icon_1_mango_grenade(),
        "ice_path_psd.vtex_c": build_icon_2_branch_path(),
        "ice_beam_psd.vtex_c": build_icon_3_fungal_beam(),
        "frozen_shelter_psd.vtex_c": build_icon_4_giant_mango_dome(),
    }


def render_hud_preview(icons: dict[str, Image.Image], out_path: str) -> None:
    """Render simulated Deadlock HUD circles preview (1, 2, 3, 4) + raw alpha inspection row."""
    keys = [
        ("freezing_grenade_psd.vtex_c", "1", "1: Mango Splash"),
        ("ice_path_psd.vtex_c", "2", "2: Galhos"),
        ("ice_beam_psd.vtex_c", "3", "3: Raio Fungos"),
        ("frozen_shelter_psd.vtex_c", "4", "4: Manga Gigante"),
    ]
    cell_w = 240
    margin_x = 40
    w = margin_x * 2 + cell_w * 4
    h = 460

    canvas = Image.new("RGBA", (w, h), (46, 40, 38, 255))
    dr = ImageDraw.Draw(canvas)

    try:
        font_badge = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 22)
        font_lbl = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 16)
    except OSError:
        font_badge = ImageFont.load_default()
        font_lbl = ImageFont.load_default()

    for idx, (fn, key_txt, label_txt) in enumerate(keys):
        cx = margin_x + idx * cell_w + cell_w // 2
        cy = 128

        ring_r = 96
        pts = []
        for i in range(48):
            ang = i * (2 * math.pi / 48.0)
            rr = ring_r + (7 if i % 2 == 0 else -2)
            pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
        dr.polygon(pts, fill=(138, 128, 125, 255))

        circle_r = 86
        dr.ellipse([cx - circle_r, cy - circle_r, cx + circle_r, cy + circle_r], fill=(225, 221, 225, 255))

        icon = icons[fn]
        a_ch = np.asarray(icon)[..., 3]
        charcoal = np.zeros((OUT_SZ, OUT_SZ, 4), dtype=np.uint8)
        charcoal[..., 0] = 48
        charcoal[..., 1] = 46
        charcoal[..., 2] = 48
        charcoal[..., 3] = a_ch
        canvas.alpha_composite(Image.fromarray(charcoal, mode="RGBA"), (cx - OUT_SZ // 2, cy - OUT_SZ // 2))

        bw, bh = 38, 34
        bx0, by0 = cx - bw // 2, cy + circle_r - 16
        dr.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=6, fill=(238, 236, 238, 255))
        dr.text((cx, by0 + bh // 2), key_txt, fill=(38, 36, 38, 255), font=font_badge, anchor="mm")

        dr.text((cx, by0 + bh + 20), label_txt, fill=(220, 215, 210, 255), font=font_lbl, anchor="mm")

        thumb_x = cx - OUT_SZ // 2
        thumb_y = 290
        dr.rectangle([thumb_x - 2, thumb_y - 2, thumb_x + OUT_SZ + 1, thumb_y + OUT_SZ + 1], fill=(14, 14, 16, 255), outline=(90, 85, 82, 255))
        canvas.alpha_composite(icon, (thumb_x, thumb_y))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.convert("RGB").save(out_path)


if __name__ == "__main__":
    out_icons = draw_ability_icons()
    preview_path = os.path.join(config.PREV_DIR, "hud_ability_icons_preview.png")
    render_hud_preview(out_icons, preview_path)
    print("Saved preview:", preview_path)
