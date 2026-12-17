"""Brand-new Biris 3D Head Sculpt & Facial Texture Modeler (v2) for Homem Manga (Kelvin).

Built 100% from scratch using ONLY:
  - work/refs/biris_1_front.jpg, biris_2_profile.jpg, biris_3_car.jpg
  - Untouched vanilla Kelvin assets in extracted/ and work/uvs/kelvin_mats.glb
  - Shared utilities: kv3_tool.py, vtex_packer.py, preview_3d.py, Source2Viewer-CLI.exe
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS_DIR)

import config  # noqa: E402
import kv3_tool  # noqa: E402
import preview_3d  # noqa: E402
import vtex_packer  # noqa: E402

REPO_ROOT = config.REPO_ROOT

VANILLA_VMDL = os.path.join(
    REPO_ROOT, "extracted", "raw", "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c"
)
VANILLA_GLB = os.path.join(REPO_ROOT, "work", "uvs", "kelvin_mats.glb")
VANILLA_MAT_RAW = os.path.join(
    REPO_ROOT, "extracted", "raw", "models", "heroes_staging", "kelvin", "materials"
)
VANILLA_MAT_DEC = os.path.join(
    REPO_ROOT, "extracted", "decompiled", "models", "heroes_staging", "kelvin", "materials"
)

REF_FRONT = os.path.join(REPO_ROOT, "work", "refs", "biris_1_front.jpg")
REF_PROFILE = os.path.join(REPO_ROOT, "work", "refs", "biris_2_profile.jpg")
REF_CAR = os.path.join(REPO_ROOT, "work", "refs", "biris_3_car.jpg")

OUT_VMDL = os.path.join(
    REPO_ROOT, "build", "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c"
)
OUT_GLB = os.path.join(REPO_ROOT, "work", "uvs", "kelvin_biris_v2.glb")

OUT_TEX_COLOR = os.path.join(REPO_ROOT, "work", "textures", "kelvin_1001_color_biris.png")
OUT_TEX_COLOR_RGB = os.path.join(REPO_ROOT, "work", "textures", "kelvin_1001_color_biris_rgb.png")
OUT_TEX_NORMAL = os.path.join(REPO_ROOT, "work", "textures", "kelvin_1001_normal_biris.png")
OUT_TEX_AO = os.path.join(REPO_ROOT, "work", "textures", "kelvin_1001_ao_biris.png")
OUT_TEX_EYE = os.path.join(REPO_ROOT, "work", "textures", "kelvin_1004_color_hazel.png")

OUT_VTEX_DIR = os.path.join(
    REPO_ROOT, "build", "models", "heroes_staging", "kelvin", "materials"
)
OUT_COMPARISON = os.path.join(
    REPO_ROOT, "work", "previews", "biris_v2_modeling_comparison.png"
)

S2V_CLI = config.S2V_CLI
DEADLOCK_GAME_DIR = config.find_deadlock_citadel_dir(required=False)


# ---------------- Math & Geometry Helpers ----------------

def smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def decode_bytes_group_v1(data: bytes, pos: int, bits: int, count: int) -> tuple[bytes, int]:
    if bits == 0:
        return b"\x00" * count, pos
    if bits == 8:
        # groups are always 16 bytes in the stream, even the last, partly used one
        return data[pos : pos + count], pos + 16
    if bits == 1:
        mask_bytes = data[pos : pos + 2]
        pos += 2
        out = bytearray(16)
        for i in range(16):
            if (mask_bytes[i >> 3] >> (i & 7)) & 1:
                out[i] = data[pos]
                pos += 1
        return bytes(out[:count]), pos
    out = bytearray(16)
    vpb = 8 // bits
    val_mask = (1 << bits) - 1
    nbytes = (16 * bits) // 8
    packed = data[pos : pos + nbytes]
    pos += nbytes
    idx = 0
    for b in packed:
        for s in range(vpb):
            v = (b >> (8 - bits * (s + 1))) & val_mask
            if v == val_mask:
                v = data[pos]
                pos += 1
            out[idx] = v
            idx += 1
    return bytes(out[:count]), pos


def decode_meshopt_v1(data: bytes, vcount: int, stride: int) -> bytes:
    """Decode zeux/meshoptimizer vertex buffer v1 (0xA1) to raw vertex bytes."""
    assert data[0] == 0xA1, f"Expected meshopt v1 header 0xA1, got {data[0]:#x}"
    block_size = min(256, (8192 // stride) & ~15)
    tail_pad = max(stride + stride // 4, 24)
    tail = data[-tail_pad:]
    last = bytearray(tail[:stride])
    channels = tail[stride : stride + stride // 4]
    pos = 1
    out = bytearray(vcount * stride)
    v_off = 0
    while v_off < vcount:
        cnt = min(block_size, vcount - v_off)
        ctrl_bytes = stride // 4
        control = data[pos : pos + ctrl_bytes]
        pos += ctrl_bytes
        lanes = []
        for k in range(stride):
            c = (control[k // 4] >> ((k % 4) * 2)) & 3
            if c == 2:
                lanes.append(b"\x00" * cnt)
            elif c == 3:
                lanes.append(data[pos : pos + cnt])
                pos += cnt
            else:
                k_bits = (0, 1, 2, 4) if c == 0 else (1, 2, 4, 8)
                groups = (cnt + 15) // 16
                hdr_bytes = (groups * 2 + 7) // 8
                hdr = data[pos : pos + hdr_bytes]
                pos += hdr_bytes
                lane = bytearray(cnt)
                for g in range(groups):
                    g_cnt = min(16, cnt - g * 16)
                    code = (hdr[g // 4] >> ((g % 4) * 2)) & 3
                    grp, pos = decode_bytes_group_v1(data, pos, k_bits[code], g_cnt)
                    lane[g * 16 : g * 16 + g_cnt] = grp
                lanes.append(bytes(lane))
        for i in range(cnt):
            dst = (v_off + i) * stride
            for ch_idx in range(stride // 4):
                ch = channels[ch_idx]
                mode = ch & 3
                b0 = lanes[ch_idx * 4 + 0][i]
                b1 = lanes[ch_idx * 4 + 1][i]
                b2 = lanes[ch_idx * 4 + 2][i]
                b3 = lanes[ch_idx * 4 + 3][i]
                if mode == 0:
                    for sub, bv in enumerate((b0, b1, b2, b3)):
                        off = ch_idx * 4 + sub
                        val = (last[off] + ((bv >> 1) ^ -(bv & 1))) & 0xFF
                        last[off] = val
                        out[dst + off] = val
                elif mode == 1:
                    for sub, (lo, hi) in enumerate(((b0, b1), (b2, b3))):
                        off = ch_idx * 4 + sub * 2
                        prev = struct.unpack_from("<H", last, off)[0]
                        dv = lo | (hi << 8)
                        val = (prev + ((dv >> 1) ^ -(dv & 1))) & 0xFFFF
                        struct.pack_into("<H", last, off, val)
                        struct.pack_into("<H", out, dst + off, val)
                elif mode == 2:
                    v = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                    prev = struct.unpack_from("<I", last, ch_idx * 4)[0]
                    shift = (32 - (ch >> 4)) & 31
                    rot = (((v << shift) | (v >> (32 - shift))) & 0xFFFFFFFF) if shift else v
                    val = rot ^ prev
                    struct.pack_into("<I", last, ch_idx * 4, val)
                    struct.pack_into("<I", out, dst + ch_idx * 4, val)
                else:
                    raise ValueError(f"Unsupported meshopt channel mode {mode}")
        v_off += cnt
    assert pos == len(data) - tail_pad, f"Meshopt decode end mismatch: {pos} != {len(data)-tail_pad}"
    return bytes(out)


def decode_index_buffer_from_glb_or_midx(pos_s2: np.ndarray, glb_tris: np.ndarray, glb_pos_s2: np.ndarray) -> np.ndarray:
    """Map LOD0 triangles or build adjacency for smoothing."""
    tree = cKDTree(glb_pos_s2)
    _, idx_map = tree.query(pos_s2)
    # Build inverse mapping if exact LOD0
    return glb_tris


def pack_oct_normal_into_u32(orig_u32: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Pack unit normals (N, 3) into bits 12..31 octahedral of Source 2 CompressedTangentFrame."""
    nx, ny, nz = normals[:, 0], normals[:, 1], normals[:, 2]
    l1 = np.abs(nx) + np.abs(ny) + np.abs(nz) + 1e-8
    ox = nx / l1
    oy = ny / l1
    neg = nz < 0.0
    ox_fold = (1.0 - np.abs(oy)) * np.where(ox >= 0.0, 1.0, -1.0)
    oy_fold = (1.0 - np.abs(ox)) * np.where(oy >= 0.0, 1.0, -1.0)
    ox = np.where(neg, ox_fold, ox)
    oy = np.where(neg, oy_fold, oy)
    qx = np.clip(np.round((ox * 0.5 + 0.5) * 1023.0), 0, 1023).astype(np.uint32)
    qy = np.clip(np.round((oy * 0.5 + 0.5) * 1023.0), 0, 1023).astype(np.uint32)
    return (orig_u32 & np.uint32(0xFFF)) | (qx << np.uint32(12)) | (qy << np.uint32(22))


def recompute_welded_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Compute smooth area-weighted vertex normals welded across coincident 3D seams."""
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)

    # Weld normals across identical 3D positions (UV seams)
    rounded = np.round(pos, 3)
    keys = {}
    for i, p in enumerate(rounded):
        k = (float(p[0]), float(p[1]), float(p[2]))
        keys.setdefault(k, []).append(i)
    for idxs in keys.values():
        if len(idxs) > 1:
            s = vn[idxs].sum(axis=0)
            vn[idxs] = s

    norms = np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8
    return vn / norms


# ---------------- 3D Craniofacial Sculpting ----------------

def sculpt_head_vertices(pos_orig: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Sculpt Kelvin's head mesh into Biris's human craniofacial proportions (Source 2 inches)."""
    p = pos_orig.copy()
    x = p[:, 0].copy()
    y = p[:, 1].copy()
    z = p[:, 2].copy()
    ay = np.abs(y)

    # Identify protected zones:
    # 1. Teeth / mouth interior UV islands (C25, C26, C27, C33, C34, C37) — strictly Z < 86.2 so hair C21 isn't matched!
    is_teeth = (z < 86.2) & (
        ((uv[:, 0] > 0.79) & (uv[:, 0] < 0.93) & (uv[:, 1] > 0.17) & (uv[:, 1] < 0.27))
        | ((uv[:, 0] > 0.79) & (uv[:, 0] < 0.815) & (uv[:, 1] > 0.38) & (uv[:, 1] < 0.51))
    )
    # 2. Ears (C5, C6 UV islands) — strictly Z < 89.4 so top hair C21 at uv=[0.83..0.88, 0.12..0.16] isn't matched!
    is_ear = (z < 89.4) & (uv[:, 0] > 0.83) & ((uv[:, 1] < 0.15) | ((uv[:, 1] > 0.68) & (uv[:, 1] < 0.83)))
    # 3. Eye socket / immediate eyelid protection around eyeballs (3.334, +-1.571, 88.629)
    d_eye_l = np.sqrt((x - 3.334) ** 2 + (y - 1.571) ** 2 + (z - 88.629) ** 2)
    d_eye_r = np.sqrt((x - 3.334) ** 2 + (y + 1.571) ** 2 + (z - 88.629) ** 2)
    d_eye = np.minimum(d_eye_l, d_eye_r)
    eye_protect = 1.0 - smoothstep(0.66, 0.92, d_eye)

    # Neck/collar anchor fade: keep X <= -0.8 at Z < 83.2 locked to jacket collar,
    # but allow full jaw sculpting up at Z >= 83.5 all the way back to X = -1.5!
    neck_free = np.maximum(smoothstep(-1.1, 0.2, x), smoothstep(82.4, 83.8, z))

    # --- A. LOWER FACE: TAPERED OVAL HUMAN JAW, CLEAN CHEEKS & COMPACT GOATEE ---
    w_jaw = smoothstep(87.8, 86.2, z) * neck_free * (1.0 - is_teeth.astype(np.float32)) * (1.0 - is_ear.astype(np.float32))

    # 1) Chin & submental floor Z_floor(x, y): lift 79.1 in shovel-beard cleanly up to ~82.0 in oval chin
    x_chin_t = smoothstep(1.0, 4.0, x)
    z_floor = 81.35 + 0.68 * x_chin_t + 0.72 * np.clip(ay / 2.1, 0.0, 1.35) ** 2 * smoothstep(1.3, 3.8, x)
    under_floor = z < z_floor
    z_lifted = np.where(under_floor, z_floor - 0.12 * np.tanh((z_floor - z) / 1.5), z)
    z = z + w_jaw * (z_lifted - z)

    # 2) Horizontal jaw width taper Y_env(x, z): eliminate blocky side-beard shelves & hanging spikes
    t_z_jaw = np.clip((z - 82.0) / 5.7, 0.0, 1.0)
    y_back = 2.10 + 1.12 * (t_z_jaw ** 0.72)
    y_front = 1.28 + 1.84 * (t_z_jaw ** 0.80)
    t_x_taper = smoothstep(0.3, 3.5, x)
    y_env = y_back * (1.0 - t_x_taper) + y_front * t_x_taper
    gonial = np.exp(-((z - 84.3) / 1.1) ** 2) * np.exp(-((x - 0.8) / 1.1) ** 2)
    y_env = y_env + 0.12 * gonial

    excess_y = np.maximum(0.0, ay - y_env)
    near_y = smoothstep(y_env * 0.68, y_env, ay)
    ay_target = np.where(
        ay > y_env,
        y_env + 0.04 * np.tanh(excess_y / 1.4),
        ay - 0.10 * near_y * (ay - y_env * 0.68),
    )
    y = y + w_jaw * (np.sign(y) * ay_target - y)

    # 3) Forward chin, cheek & mustache projection X_env(y, z)
    ay_new = np.abs(y)
    y_curve = np.sqrt(np.maximum(0.0, 1.0 - np.clip(ay_new / (y_env + 0.25), 0.0, 0.98) ** 2))
    # Natural human chin-labiomental-lip curve (biris_2_profile: subtle labiomental dip at 84.1, rounded chin goatee at 82.8)
    z_pts = np.array([81.6, 82.2, 82.85, 83.6, 84.25, 84.95, 85.55, 86.2, 87.5])
    x_pts = np.array([3.30, 4.48, 5.04,  4.86, 4.58,  4.88,  4.84,  4.86, 4.70])
    x_mid_env = np.interp(z, z_pts, x_pts)
    x_env = 0.60 + (x_mid_env - 0.60) * (0.35 + 0.65 * y_curve)

    # Aggressively flatten Kelvin's bulky walrus handlebar mustache wings (Z~84.0..86.1) onto cheek/lip contour
    w_stache_flatten = smoothstep(83.8, 84.5, z) * smoothstep(86.3, 85.7, z) * smoothstep(3.2, 4.2, x)
    x_stache_smooth = np.minimum(x, x_env + 0.02)
    x = x + w_jaw * w_stache_flatten * (x_stache_smooth - x)
    # Lift mouth corners (|Y|~0.55..1.45) to remove sad/grumpy downturn
    w_frown_lift = smoothstep(0.45, 0.90, ay_new) * smoothstep(2.2, 1.35, ay_new) * np.exp(-((z - 84.60) / 0.55) ** 2) * smoothstep(3.4, 4.3, x)
    z = z + 0.26 * w_frown_lift * w_jaw

    # Compress ALL excess X > x_env below nose base (Z < 86.3)
    w_chin_x = smoothstep(86.35, 85.5, z) * w_jaw
    over_x = x > x_env
    x_compressed = np.where(over_x, x_env + 0.04 * np.tanh((x - x_env) / 1.5), x)
    lip_safe = (ay_new < 1.15) & (z > 84.55) & (z < 85.45) & (pos_orig[:, 0] > 4.4)
    x_compressed = np.where(lip_safe, np.maximum(x_compressed, 4.78), x_compressed)
    x = x + w_chin_x * (x_compressed - x)

    # --- B. NOSE & MID-CHEEK CONTOUR ---
    # Straighten dorsal nose bridge & soften hooked nasal tip (biris_2_profile)
    w_nose_tip = np.exp(-((z - 86.52) / 0.52) ** 2) * np.exp(-(ay_new / 0.52) ** 2) * smoothstep(4.6, 5.4, x)
    x = x - 0.28 * w_nose_tip
    z = z + 0.20 * w_nose_tip
    w_dorsal = np.exp(-((z - 87.55) / 0.60) ** 2) * np.exp(-(ay_new / 0.45) ** 2) * smoothstep(4.5, 5.1, x)
    x = x - 0.14 * w_dorsal
    w_alar = np.exp(-((z - 86.78) / 0.55) ** 2) * smoothstep(0.18, 0.45, ay_new) * smoothstep(1.05, 0.68, ay_new) * smoothstep(4.2, 5.0, x)
    y = y + np.sign(y) * 0.08 * w_alar
    w_cheek = np.exp(-((z - 87.2) / 0.85) ** 2) * np.exp(-((ay_new - 1.95) / 0.65) ** 2) * smoothstep(3.0, 4.0, x)
    x = x + 0.12 * w_cheek * (1.0 - eye_protect)

    # --- C. RELAX ANGRY BROW FURROW INTO CALM HORIZONTAL BIRIS BROWS ---
    w_brow_in = (
        smoothstep(88.90, 89.22, z)
        * smoothstep(90.75, 90.00, z)
        * smoothstep(1.35, 0.45, ay_new)
        * smoothstep(3.0, 4.0, x)
        * (1.0 - eye_protect)
    )
    w_brow_out = (
        smoothstep(88.95, 89.40, z)
        * smoothstep(90.95, 90.05, z)
        * smoothstep(1.00, 1.55, ay_new)
        * smoothstep(2.85, 2.05, ay_new)
        * smoothstep(2.6, 3.6, x)
        * (1.0 - eye_protect)
    )
    z = z + 0.36 * w_brow_in - 0.38 * w_brow_out
    w_brow_x = smoothstep(89.0, 89.4, z) * smoothstep(90.6, 89.9, z) * smoothstep(2.6, 0.4, ay_new) * smoothstep(3.2, 4.1, x)
    x = x - 0.16 * w_brow_x - 0.24 * w_brow_out + 0.18 * np.exp(-(ay_new / 0.40) ** 2) * np.exp(-((z - 89.45) / 0.42) ** 2) * smoothstep(3.5, 4.3, x)

    # --- D. TOUSLED WAVY MEDIUM-SHORT HAIR (FULLER NATURAL BIRIS VOLUME, NO VERTICAL HORN) ---
    w_temple = (
        smoothstep(88.5, 89.3, z)
        * smoothstep(93.2, 92.2, z)
        * smoothstep(3.10, 3.55, ay_new)
        * smoothstep(-2.6, -1.5, x)
        * smoothstep(2.8, 1.8, x)
        * (1.0 - is_ear.astype(np.float32))
    )
    ay_tuck = np.minimum(ay_new, 3.20 + 0.14 * np.maximum(0.0, ay_new - 3.20))
    y = y + w_temple * (np.sign(y) * ay_tuck - y)

    # Smooth rounded occipital & fuller wavy crown cap (~94.15 in peak, matching biris_1/2/3 hair volume!)
    w_top = smoothstep(89.8, 91.6, z) * (1.0 - is_teeth.astype(np.float32))
    x_hair_tgt = np.where(x > 3.65, 3.65 + 0.40 * (x - 3.65), x)
    w_back_round = smoothstep(-3.2, -5.8, x) * smoothstep(88.0, 91.2, z)
    x = x + 0.65 * w_back_round * (1.0 - w_top)
    x_hair_tgt = x_hair_tgt + 0.65 * w_back_round
    ay_top_tgt = np.where(ay_new > 3.30, 3.30 + 0.20 * (ay_new - 3.30), ay_new)
    dx_c = (x_hair_tgt + 0.2) / 4.7
    dy_c = ay_top_tgt / 3.9
    r2_c = np.clip(dx_c * dx_c + dy_c * dy_c, 0.0, 1.25)
    z_crown_cap = 94.15 - 1.85 * r2_c
    w_fringe = smoothstep(91.2, 92.6, z) * smoothstep(2.3, 3.7, x)
    z_hair_tgt = np.minimum(z, z_crown_cap) - 0.14 * w_fringe
    wave = 0.11 * np.sin(y * 1.45 + x * 0.90) * smoothstep(91.4, 93.0, z)

    x = x + w_top * (x_hair_tgt - x)
    y = y + w_top * (np.sign(y) * ay_top_tgt - y)
    z = z + w_top * (z_hair_tgt + wave - z)

    out = np.stack([x, y, z], axis=1).astype(np.float32)
    out[is_teeth] = pos_orig[is_teeth]
    out[is_ear] = pos_orig[is_ear]
    return out


def smooth_sculpted_zones(pos_orig: np.ndarray, pos_sculpted: np.ndarray, tris: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Apply welded Laplacian smoothing across sculpted cheeks, jaw, mustache-wings, and top hair."""
    disp = np.linalg.norm(pos_sculpted - pos_orig, axis=1)
    is_teeth = (pos_orig[:, 2] < 86.2) & (
        ((uv[:, 0] > 0.79) & (uv[:, 0] < 0.93) & (uv[:, 1] > 0.17) & (uv[:, 1] < 0.27))
        | ((uv[:, 0] > 0.79) & (uv[:, 0] < 0.815) & (uv[:, 1] > 0.38) & (uv[:, 1] < 0.51))
    )
    is_ear = (pos_orig[:, 2] < 89.4) & (uv[:, 0] > 0.83) & ((uv[:, 1] < 0.15) | ((uv[:, 1] > 0.68) & (uv[:, 1] < 0.83)))
    ay = np.abs(pos_sculpted[:, 1])
    z = pos_sculpted[:, 2]
    x = pos_sculpted[:, 0]

    # Smooth ALL jaw/lower-cheek/beard-seam zones (Z < 87.3, X > 0.0) + brow ridge + strongly displaced hair
    w_jaw_smooth = smoothstep(87.4, 86.2, z) * smoothstep(-0.3, 0.8, x)
    w_brow_smooth = 0.68 * smoothstep(88.9, 89.2, z) * smoothstep(90.7, 90.2, z) * smoothstep(2.7, 1.7, ay) * smoothstep(2.8, 3.6, x)
    w_disp_smooth = smoothstep(0.20, 0.80, disp)
    w_smooth = np.maximum.reduce([0.75 * w_jaw_smooth, w_brow_smooth, w_disp_smooth]) * (1.0 - is_teeth.astype(np.float32)) * (1.0 - is_ear.astype(np.float32))
    # Protect crisp nose tip and central lip parting line
    lip_mask = smoothstep(1.05, 0.65, ay) * np.exp(-((z - 84.95) / 0.35) ** 2) * smoothstep(4.2, 4.7, x)
    nose_mask = smoothstep(0.75, 0.40, ay) * np.exp(-((z - 86.65) / 0.50) ** 2) * smoothstep(4.7, 5.3, x)
    w_smooth = w_smooth * (1.0 - 0.90 * lip_mask) * (1.0 - 0.90 * nose_mask)

    rounded = np.round(pos_orig, 3)
    weld_map = {}
    vid_to_weld = np.zeros(len(pos_orig), dtype=np.int32)
    unique_groups = []
    for i, p in enumerate(rounded):
        k = (float(p[0]), float(p[1]), float(p[2]))
        if k not in weld_map:
            weld_map[k] = len(unique_groups)
            unique_groups.append([])
        gid = weld_map[k]
        vid_to_weld[i] = gid
        unique_groups[gid].append(i)

    nw = len(unique_groups)
    adj = [set() for _ in range(nw)]
    for a, b, c in tris:
        ga, gb, gc = int(vid_to_weld[a]), int(vid_to_weld[b]), int(vid_to_weld[c])
        if ga != gb:
            adj[ga].add(gb); adj[gb].add(ga)
        if gb != gc:
            adj[gb].add(gc); adj[gc].add(gb)
        if gc != ga:
            adj[gc].add(ga); adj[ga].add(gc)

    w_pos = np.zeros((nw, 3), dtype=np.float32)
    w_wt = np.zeros(nw, dtype=np.float32)
    for gid, idxs in enumerate(unique_groups):
        w_pos[gid] = pos_sculpted[idxs].mean(axis=0)
        w_wt[gid] = float(w_smooth[idxs].mean())

    for _ in range(5):
        nxt = w_pos.copy()
        for gid in range(nw):
            wt = w_wt[gid]
            if wt > 0.02 and adj[gid]:
                nbrs = list(adj[gid])
                avg = w_pos[nbrs].mean(axis=0)
                nxt[gid] = w_pos[gid] * (1.0 - 0.50 * wt) + avg * (0.50 * wt)
        w_pos = nxt

    out = pos_sculpted.copy()
    for gid, idxs in enumerate(unique_groups):
        if w_wt[gid] > 0.02:
            out[idxs] = w_pos[gid]
    return out


# ---------------- 3D-to-UV Rasterizer & Texture Pipeline ----------------

def rasterize_3d_uv_maps(pos_s2: np.ndarray, nrm_s2: np.ndarray, uv: np.ndarray, tris: np.ndarray, res: int = 2048):
    """Rasterize sculpted 3D positions, normals, and strict/dilated UV island masks onto a res x res UV grid."""
    pos_map = np.zeros((res, res, 3), dtype=np.float32)
    nrm_map = np.zeros((res, res, 3), dtype=np.float32)
    valid_strict = np.zeros((res, res), dtype=bool)

    px_u = uv[:, 0] * (res - 1)
    px_v = uv[:, 1] * (res - 1)

    for a, b, c in tris:
        ax, ay = float(px_u[a]), float(px_v[a])
        bx, by = float(px_u[b]), float(px_v[b])
        cx, cy = float(px_u[c]), float(px_v[c])
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(res - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(res - 1, int(np.ceil(max(ay, by, cy))))
        if x1 < x0 or y1 < y0:
            continue

        gx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :] + 0.5
        gy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None] + 0.5
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) * inv_d
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue

        w0i = w0[inside][:, None]
        w1i = w1[inside][:, None]
        w2i = w2[inside][:, None]
        p_interp = w0i * pos_s2[a] + w1i * pos_s2[b] + w2i * pos_s2[c]
        n_interp = w0i * nrm_s2[a] + w1i * nrm_s2[b] + w2i * nrm_s2[c]

        sub_v = valid_strict[y0 : y1 + 1, x0 : x1 + 1]
        sub_p = pos_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_n = nrm_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_v[inside] = True
        sub_p[inside] = p_interp
        sub_n[inside] = n_interp

    valid = valid_strict.copy()
    if np.any(valid_strict) and not np.all(valid_strict):
        _, nearest_idx = distance_transform_edt(~valid_strict, return_indices=True)
        dist = distance_transform_edt(~valid_strict)
        dilate_mask = (~valid_strict) & (dist <= 16.0)
        pos_map[dilate_mask] = pos_map[nearest_idx[0][dilate_mask], nearest_idx[1][dilate_mask]]
        nrm_map[dilate_mask] = nrm_map[nearest_idx[0][dilate_mask], nearest_idx[1][dilate_mask]]
        valid = valid_strict | dilate_mask

    return pos_map, nrm_map, valid, valid_strict


def prepare_painterly_front_photo() -> tuple[np.ndarray, dict]:
    """Deskew biris_1_front.jpg, remove outdoor snow glare, and apply Deadlock painterly filtering."""
    bgr = cv2.imread(REF_FRONT)
    assert bgr is not None, f"Cannot read {REF_FRONT}"
    h, w = bgr.shape[:2]

    # Landmarks measured on biris_1_front.jpg:
    # Viewer-left eye (Biris right eye, Y<0): (320, 286)
    # Viewer-right eye (Biris left eye, Y>0): (478, 323)
    eye_r = np.array([320.0, 286.0])
    eye_l = np.array([478.0, 323.0])
    mid = (eye_r + eye_l) * 0.5
    angle_deg = float(np.degrees(np.arctan2(eye_l[1] - eye_r[1], eye_l[0] - eye_r[0])))

    # Rotate so eyes are horizontal around midpoint, keep scale=1
    M = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), angle_deg, 1.0)
    deskew = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Transform key landmarks into deskewed pixel space
    def xf(pt):
        return (M[:, :2] @ np.array(pt, dtype=np.float64)) + M[:, 2]

    lm = {
        "eye_r": xf((320.0, 286.0)),
        "eye_l": xf((478.0, 323.0)),
        "eye_mid": xf((399.0, 304.5)),
        "brow_mid": xf((405.0, 252.0)),
        "nose_tip": xf((385.0, 366.0)),
        "stache_mid": xf((380.0, 404.0)),
        "mouth_mid": xf((374.0, 424.0)),
        "soul_mid": xf((368.0, 464.0)),
        "chin_bot": xf((358.0, 560.0)),
    }

    # Edge-preserving bilateral filter (2 passes) to convert camera sensor pores into clean painted planes
    filt = cv2.bilateralFilter(deskew, d=9, sigmaColor=28, sigmaSpace=28)
    filt = cv2.bilateralFilter(filt, d=7, sigmaColor=20, sigmaSpace=18)

    # Subtle snow-glare compression & Deadlock warm skin harmonization using biris_3_car & vanilla Kelvin palette
    rgb = cv2.cvtColor(filt, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Compress bright highlights gently (tame harsh white snow reflection on forehead/nose)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hi = np.clip((lum - 180.0) / 75.0, 0.0, 1.0)
    scale_hi = 1.0 - 0.14 * hi
    rgb = rgb * scale_hi[..., None]

    # Harmonize overall skin warmth/brightness toward Deadlock's painted hero shader (~[172, 128, 104])
    # Measure clean cheek sample on deskewed photo around x=270..310, y=340..380
    cheek_sample = rgb[335:375, 275:315].mean(axis=(0, 1))
    target_skin = np.array([173.0, 129.0, 105.0], dtype=np.float32)
    gain = np.clip(target_skin / (cheek_sample + 1e-4), 0.72, 1.15)
    # Apply partial gain (75% toward Deadlock skin luminance/warmth, 25% natural Biris photo tones)
    gain_blend = 0.25 + 0.75 * gain
    rgb = np.clip(rgb * gain_blend[None, None, :], 0.0, 255.0)

    # Also sample Biris's real hair & beard tones from biris_2_profile & biris_3_car
    b2 = cv2.cvtColor(cv2.imread(REF_PROFILE), cv2.COLOR_BGR2RGB).astype(np.float32)
    b3 = cv2.cvtColor(cv2.imread(REF_CAR), cv2.COLOR_BGR2RGB).astype(np.float32)
    hair_b2 = b2[240:300, 340:420].mean(axis=(0, 1))
    hair_b3 = b3[185:235, 210:275].mean(axis=(0, 1))
    # Warm chestnut brown balanced for Deadlock lighting (rich brown, NOT grayish-taupe!)
    hair_base = np.array([82.0, 56.0, 40.0], dtype=np.float32)
    beard_sample = rgb[495:540, 315:395].mean(axis=(0, 1))

    lm["hair_base"] = hair_base
    lm["beard_base"] = np.array([92.0, 62.0, 44.0], dtype=np.float32)
    lm["skin_base"] = target_skin
    return rgb, lm


def build_biris_textures(pos_s2: np.ndarray, nrm_s2: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> None:
    """Synthesize albedo, normal, AO, and hazel eye textures strictly from work/refs/ + vanilla assets."""
    res = 2048
    van_col = np.array(Image.open(os.path.join(VANILLA_MAT_DEC, "kelvin_1001_color_png_1af20abd.png")).convert("RGBA"))
    van_nrm = np.array(Image.open(os.path.join(VANILLA_MAT_DEC, "kelvin_1001_normal_png_f6195359.png")).convert("RGBA"))
    van_ao = np.array(Image.open(os.path.join(VANILLA_MAT_DEC, "kelvin_1001_ao_png_12fd5980.png")).convert("RGBA"))
    van_eye = np.array(Image.open(os.path.join(VANILLA_MAT_DEC, "kelvin_1004_color_png_8e0b48e5.png")).convert("RGBA"))

    # 1) Rasterize sculpted 3D surface in UV space
    pos_map, nrm_map, valid, valid_strict = rasterize_3d_uv_maps(pos_s2, nrm_s2, uv, tris, res=res)
    px_x = pos_map[..., 0]
    px_y = pos_map[..., 1]
    px_z = pos_map[..., 2]
    ay = np.abs(px_y)

    uu = np.linspace(0.0, 1.0, res, dtype=np.float32)[None, :]
    vv = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]

    is_ear_uv = (px_z < 89.4) & (uu > 0.815) & ((vv < 0.162) | ((vv > 0.665) & (vv < 0.840)))
    is_teeth_uv = (px_z < 86.2) & (
        ((uu > 0.790) & (uu < 0.930) & (vv > 0.168) & (vv < 0.270))
        | ((uu > 0.790) & (uu < 0.816) & (vv > 0.380) & (vv < 0.510))
    )
    # Goggle straps: ONLY paint empty/non-head-mesh regions (exclude ALL real head/hair/neck/chin UV islands!)
    is_strap1 = (uu < 0.290) & (vv > 0.105) & (vv < 0.228) & (~valid_strict)
    is_strap2 = (uu > 0.605) & (uu < 0.905) & (vv > 0.165) & (vv < 0.305) & (~is_teeth_uv) & (~valid_strict)
    is_strap_uv = is_strap1 | is_strap2

    # 2) Prepare deskewed painterly Biris front photo & piecewise 3D-to-photo mapping
    photo_rgb, lm = prepare_painterly_front_photo()
    eye_dist_px = float(lm["eye_l"][0] - lm["eye_r"][0])
    y_to_px_scale = eye_dist_px / 3.142

    z_anchors = np.array([91.2, 89.75, 88.63, 86.60], dtype=np.float32)
    py_anchors = np.array([
        lm["brow_mid"][1] - 28.0,
        lm["brow_mid"][1] - 4.0,
        lm["eye_mid"][1],
        lm["nose_tip"][1],
    ], dtype=np.float32)
    px_mid_anchors = np.array([
        lm["brow_mid"][0],
        lm["brow_mid"][0],
        lm["eye_mid"][0],
        lm["nose_tip"][0],
    ], dtype=np.float32)

    photo_py = np.interp(px_z, z_anchors[::-1], py_anchors[::-1])
    photo_cx = np.interp(px_z, z_anchors[::-1], px_mid_anchors[::-1])
    photo_px = photo_cx + px_y * y_to_px_scale

    sampled_photo = cv2.remap(
        photo_rgb,
        photo_px.astype(np.float32),
        photo_py.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # 3) Clean-shaven warm Biris base skin
    skin_base = lm["skin_base"]
    hair_base = lm["hair_base"]
    beard_base = lm["beard_base"]

    sub_shadow = smoothstep(82.8, 81.2, px_z) * smoothstep(3.2, 1.5, px_x)
    rosy_cheek = np.exp(-((px_z - 87.1) / 1.2) ** 2) * np.exp(-((ay - 1.95) / 1.0) ** 2) * smoothstep(2.5, 4.0, px_x)
    rosy_nose = np.exp(-((px_z - 86.7) / 0.8) ** 2) * np.exp(-(ay / 0.65) ** 2) * smoothstep(4.2, 5.2, px_x)
    base_skin_map = np.broadcast_to(skin_base, (res, res, 3)).copy()
    base_skin_map += (rosy_cheek[..., None] * 0.6 + rosy_nose[..., None] * 0.7) * np.array([12.0, -3.0, -4.0], dtype=np.float32)
    base_skin_map -= sub_shadow[..., None] * np.array([16.0, 14.0, 12.0], dtype=np.float32)

    d_eye_3d = np.minimum(
        np.sqrt((px_x - 3.334) ** 2 + (px_y - 1.571) ** 2 + (px_z - 88.629) ** 2),
        np.sqrt((px_x - 3.334) ** 2 + (px_y + 1.571) ** 2 + (px_z - 88.629) ** 2),
    )
    w_photo = (
        smoothstep(2.55, 1.60, ay)
        * smoothstep(2.3, 3.2, px_x)
        * smoothstep(86.30, 86.80, px_z)
        * smoothstep(90.35, 89.70, px_z)
        * smoothstep(0.45, 0.68, d_eye_3d)
    )
    albedo = base_skin_map * (1.0 - w_photo[..., None]) + sampled_photo * w_photo[..., None]

    # Clean eyelid lash line
    van_rgb = van_col[..., :3].astype(np.float32)
    w_lash = smoothstep(0.65, 0.42, d_eye_3d) * smoothstep(89.05, 88.80, px_z)
    van_lum = van_rgb.mean(axis=-1)
    is_van_lash = (van_lum < 85.0) & (w_lash > 0.1)
    albedo[is_van_lash] = albedo[is_van_lash] * 0.35 + van_rgb[is_van_lash] * 0.65

    # Calm horizontal straight eyebrows (cleanly clear out Kelvin's angled brow ridge first!)
    w_brow_zone = smoothstep(0.25, 0.50, ay) * smoothstep(2.25, 1.90, ay) * smoothstep(89.05, 89.30, px_z) * smoothstep(90.55, 90.20, px_z) * smoothstep(3.2, 3.8, px_x)
    albedo = albedo * (1.0 - w_brow_zone[..., None] * 0.55) + base_skin_map * (w_brow_zone[..., None] * 0.55)

    # 4) Rich painterly hair & facial hair strand texture
    rng = np.random.default_rng(42)
    strand_fine = cv2.GaussianBlur(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), (3, 15), 0)
    strand_coarse = cv2.GaussianBlur(rng.normal(0.0, 1.0, (res, res)).astype(np.float32), (5, 25), 0)
    hair_var = np.clip(0.6 * strand_fine + 0.4 * strand_coarse, -1.0, 1.0)

    # Straight calm horizontal Biris brows along Z=89.56 (natural thickness, zero V-scowl)
    z_brow_c = 89.56 - 0.02 * smoothstep(1.2, 2.0, ay)
    w_brow_paint = smoothstep(0.28, 0.48, ay) * smoothstep(2.15, 1.82, ay) * np.exp(-((px_z - z_brow_c) / 0.20) ** 2) * smoothstep(3.4, 4.0, px_x)
    brow_col = hair_base[None, None, :] * (0.90 + 0.16 * hair_var[..., None])
    albedo = albedo * (1.0 - w_brow_paint[..., None] * 0.88) + brow_col * (w_brow_paint[..., None] * 0.88)

    # 4a) Parted mustache: clear clean-shaven philtrum gap |Y| < 0.20, tapered brown wings past mouth corners!
    z_stache_c = 85.46 - 0.26 * smoothstep(0.3, 1.50, ay)
    w_stache_y = smoothstep(0.16, 0.30, ay) * smoothstep(1.58, 1.24, ay)
    w_stache_z = np.exp(-((px_z - z_stache_c) / 0.22) ** 2)
    w_stache_x = smoothstep(3.8, 4.35, px_x)
    w_stache = np.clip(w_stache_y * w_stache_z * w_stache_x * 1.25, 0.0, 1.0)
    stache_col = beard_base[None, None, :] * (0.92 + 0.22 * hair_var[..., None])
    albedo = albedo * (1.0 - w_stache[..., None] * 0.90) + stache_col * (w_stache[..., None] * 0.90)

    # 4b) Lips (Z~84.70..85.18, |Y|<1.02)
    w_lips = np.exp(-((px_z - 84.94) / 0.18) ** 2) * smoothstep(1.06, 0.72, ay) * smoothstep(4.1, 4.55, px_x)
    lip_col = np.array([150.0, 94.0, 82.0], dtype=np.float32)
    albedo = albedo * (1.0 - w_lips[..., None] * 0.62) + lip_col[None, None, :] * (w_lips[..., None] * 0.62)

    # 4c) Soul patch directly below lower lip (|Y|<0.26, Z~84.02..84.42)
    w_soul = smoothstep(0.32, 0.14, ay) * np.exp(-((px_z - 84.22) / 0.19) ** 2) * smoothstep(4.0, 4.45, px_x)
    soul_col = beard_base[None, None, :] * (0.80 + 0.18 * hair_var[..., None])
    albedo = albedo * (1.0 - w_soul[..., None] * 0.94) + soul_col * (w_soul[..., None] * 0.94)

    # 4d) Compact chin goatee + cleanly trimmed jawline beard with soft organic hair edge
    t_side = smoothstep(0.95, 2.2, ay) * smoothstep(3.8, 0.8, px_x)
    z_trim_top = 83.42 + 0.92 * t_side + 0.06 * strand_coarse
    z_trim_bot = 81.65 + 1.45 * smoothstep(3.0, 0.4, px_x)
    w_beard_top = smoothstep(z_trim_top + 0.18, z_trim_top - 0.14, px_z)
    w_beard_bot = smoothstep(z_trim_bot - 0.15, z_trim_bot + 0.22, px_z)
    w_beard_x = smoothstep(0.20, 0.95, px_x)
    w_goatee = np.clip(w_beard_top * w_beard_bot * w_beard_x * (~is_ear_uv) * (~is_teeth_uv), 0.0, 1.0)
    goatee_col = beard_base[None, None, :] * (0.94 + 0.22 * hair_var[..., None])
    albedo = albedo * (1.0 - w_goatee[..., None] * 0.90) + goatee_col * (w_goatee[..., None] * 0.90)

    # 5) Scalp Hair, Sideburns & Temple Hair (with natural tousled wavy hairline over upper forehead)
    z_hairline_front = 90.65 + 0.16 * np.sin(px_y * 2.1 + 0.5) + 0.24 * np.clip(ay / 2.2, 0.0, 1.5) ** 2
    w_hair_top = smoothstep(z_hairline_front - 0.35, z_hairline_front + 0.35, px_z)
    w_hair_back = smoothstep(0.2, -1.0, px_x) * smoothstep(83.5, 84.5, px_z)
    w_sideburn = smoothstep(1.50, 0.70, px_x) * smoothstep(85.8, 86.8, px_z) * smoothstep(2.6, 3.2, ay)
    w_hair = np.clip(np.maximum.reduce([w_hair_top, w_hair_back, w_sideburn]), 0.0, 1.0)
    w_hair = w_hair * (~is_ear_uv).astype(np.float32) * (~is_teeth_uv).astype(np.float32)

    crown_hi = smoothstep(91.2, 93.4, px_z) * smoothstep(-1.0, 2.5, px_x)
    hair_col = hair_base[None, None, :] * (0.90 + 0.26 * crown_hi[..., None] + 0.18 * hair_var[..., None])
    hair_col = np.clip(hair_col, 28.0, 138.0)
    albedo = albedo * (1.0 - w_hair[..., None]) + hair_col * w_hair[..., None]

    # 6) Ears
    ear_tint = np.clip(van_rgb * (skin_base[None, None, :] / np.array([170.0, 128.0, 102.0])), 0.0, 255.0)
    albedo[is_ear_uv] = ear_tint[is_ear_uv]

    # 7) Teeth / mouth interior
    teeth_mask = is_teeth_uv & (vv < 0.225)
    gums_mask = is_teeth_uv & (~teeth_mask)
    albedo[teeth_mask] = np.array([218.0, 208.0, 195.0], dtype=np.float32)
    albedo[gums_mask] = np.array([145.0, 78.0, 74.0], dtype=np.float32)

    # 8) Goggle straps (clean mango-orange #F57612 with forest-green #267624 center stripe, zero mesh bleed!)
    mango = np.array([245.0, 118.0, 18.0], dtype=np.float32)
    forest = np.array([38.0, 118.0, 36.0], dtype=np.float32)
    is_blue_stripe = is_strap_uv & (van_rgb[..., 2] > van_rgb[..., 0] + 45) & (van_rgb[..., 1] < 140)
    albedo[is_strap_uv] = mango
    albedo[is_blue_stripe] = forest

    bg_mask = (~valid) & (~is_strap_uv) & (~is_teeth_uv) & (~is_ear_uv)
    albedo[bg_mask] = skin_base

    # Save albedo RGB + RGBA (preserving exact original Metalness Alpha!)
    albedo_u8 = np.clip(np.round(albedo), 0, 255).astype(np.uint8)
    Image.fromarray(albedo_u8, "RGB").save(OUT_TEX_COLOR_RGB)
    albedo_rgba = np.dstack([albedo_u8, van_col[..., 3]])
    Image.fromarray(albedo_rgba, "RGBA").save(OUT_TEX_COLOR)

    # --- NORMAL MAP ---
    nrm_out = van_nrm[..., :3].astype(np.float32)
    flat_n = np.array([128.0, 128.0, 255.0], dtype=np.float32)
    is_facial_hair_or_lip = np.maximum.reduce([w_goatee, w_stache, w_soul, w_lips])
    shaved_zone = (
        smoothstep(87.9, 87.2, px_z)
        * smoothstep(0.0, 1.5, px_x)
        * (1.0 - is_facial_hair_or_lip)
        * (1.0 - w_hair)
        * (~is_ear_uv).astype(np.float32)
        * (~is_teeth_uv).astype(np.float32)
    )
    nose_keep = smoothstep(0.95, 0.55, ay) * smoothstep(86.0, 86.5, px_z)
    shaved_zone = shaved_zone * (1.0 - 0.85 * nose_keep)
    brow_smooth = smoothstep(2.2, 0.4, ay) * np.exp(-((px_z - 89.65) / 0.70) ** 2) * smoothstep(3.0, 4.0, px_x)
    beard_soft = np.maximum(w_goatee, w_stache) * 0.55

    nrm_flatten = np.clip(0.86 * shaved_zone + 0.80 * brow_smooth + beard_soft, 0.0, 0.90)
    nrm_out = nrm_out * (1.0 - nrm_flatten[..., None]) + flat_n[None, None, :] * nrm_flatten[..., None]
    nrm_rgba = np.dstack([np.clip(np.round(nrm_out), 0, 255).astype(np.uint8), van_nrm[..., 3]])
    Image.fromarray(nrm_rgba, "RGBA").save(OUT_TEX_NORMAL)

    # --- AO MAP: also brighten under-eye sockets and brow furrow ---
    ao_out = van_ao[..., :3].astype(np.float32)
    eye_undereye_lift = smoothstep(0.95, 0.50, np.abs(ay - 1.45)) * np.exp(-((px_z - 88.25) / 0.45) ** 2) * smoothstep(3.1, 3.8, px_x)
    ao_lift = np.clip(0.85 * shaved_zone + 0.78 * brow_smooth + 0.55 * eye_undereye_lift + 0.55 * np.maximum(w_goatee, w_stache), 0.0, 0.88)
    ao_target = np.array([232.0, 232.0, 232.0], dtype=np.float32)
    ao_out = ao_out * (1.0 - ao_lift[..., None]) + ao_target[None, None, :] * ao_lift[..., None]
    ao_rgba = np.dstack([np.clip(np.round(ao_out), 0, 255).astype(np.uint8), van_ao[..., 3]])
    Image.fromarray(ao_rgba, "RGBA").save(OUT_TEX_AO)

    # --- HAZEL EYE TEXTURE (kelvin_1004_color_hazel.png) ---
    eye_rgb = van_eye[..., :3].astype(np.float32)
    eh, ew = eye_rgb.shape[:2]
    # Detect blue iris pixels (B notably higher than R)
    blue_iris = np.clip((eye_rgb[..., 2] - eye_rgb[..., 0] - 8.0) / 45.0, 0.0, 1.0)
    # Radial distance from pupil center (~(127, 130) on 256x256)
    ey_g, ex_g = np.mgrid[0:eh, 0:ew]
    er = np.sqrt((ex_g - 127.0) ** 2 + (ey_g - 130.0) ** 2)
    inner_t = np.clip((er - 12.0) / 16.0, 0.0, 1.0)
    # Warm golden-amber inner hazel -> rich dark chestnut outer iris
    hazel_inner = np.array([152.0, 108.0, 48.0], dtype=np.float32)
    hazel_outer = np.array([78.0, 50.0, 28.0], dtype=np.float32)
    hazel_col = hazel_inner * (1.0 - inner_t[..., None]) + hazel_outer * inner_t[..., None]
    # Preserve relative luminance variations of original iris
    lum_ratio = np.clip(eye_rgb.mean(axis=-1, keepdims=True) / 110.0, 0.45, 1.35)
    hazel_lit = np.clip(hazel_col * lum_ratio, 12.0, 225.0)
    eye_out = eye_rgb * (1.0 - blue_iris[..., None]) + hazel_lit * blue_iris[..., None]
    eye_rgba = np.dstack([np.clip(np.round(eye_out), 0, 255).astype(np.uint8), van_eye[..., 3]])
    Image.fromarray(eye_rgba, "RGBA").save(OUT_TEX_EYE)


# ---------------- VMDL Patching, Export, Verify & Preview ----------------

def write_sculpted_vmdl_and_export_glb() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode vanilla kelvin.vmdl_c, sculpt LOD0/LOD1/LOD2 head buffers, write OUT_VMDL, verify & export GLB."""
    raw = open(VANILLA_VMDL, "rb").read()
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(raw)
    blocks = list(blocks)

    # Load vanilla GLB triangles for LOD0 normal recomputation
    glb_prims = preview_3d.load_glb(VANILLA_GLB)
    glb_head_tris = glb_prims[0][4]

    ctrl_idx = next(i for i, (bt, _) in enumerate(blocks) if bt == "CTRL")
    fmt_guid, _, _, ctrl_root = kv3_tool.decode_kv3(blocks[ctrl_idx][1])
    em = ctrl_root.value["embedded_meshes"].value

    lod0_pos_sculpted = None
    lod0_nrm_sculpted = None
    lod0_uv = None

    for mesh_kv in em:
        mv = mesh_kv.value
        mname = mv["m_Name"].value
        if not mname.startswith("body"):
            continue
        db_idx = mv["m_nDataBlock"].value
        vb0 = mv["m_vertexBuffers"].value[0].value
        vb_blk = vb0["m_nBlockIndex"].value
        vcount = vb0["m_nElementCount"].value
        stride = vb0["m_nElementSizeInBytes"].value
        assert stride == 28, f"Unexpected stride {stride}"

        # Find head draw call vertex count
        _, _, _, mdat = kv3_tool.decode_kv3(blocks[db_idx][1])
        dc0 = mdat.value["m_sceneObjects"].value[0].value["m_drawCalls"].value[0].value
        head_vcount = dc0["m_nVertexCount"].value
        print(f"Processing {mname}: vb_blk={vb_blk}, total_verts={vcount}, head_verts={head_vcount}")

        vb_raw = bytearray(decode_meshopt_v1(blocks[vb_blk][1], vcount, stride))

        # Parse full buffer as structured arrays
        floats = np.frombuffer(vb_raw, dtype=np.float32).reshape(vcount, 7).copy()
        halfs = np.frombuffer(vb_raw, dtype=np.float16).reshape(vcount, 14)
        u32s = np.frombuffer(vb_raw, dtype=np.uint32).reshape(vcount, 7).copy()

        pos_head = floats[:head_vcount, :3]
        uv_head = halfs[:head_vcount, 6:8].astype(np.float32)

        sculpted = sculpt_head_vertices(pos_head, uv_head)
        if mname == "body":
            sculpted = smooth_sculpted_zones(pos_head, sculpted, glb_head_tris, uv_head)
            nrm_head = recompute_welded_normals(sculpted, glb_head_tris)
            u32s[:head_vcount, 4] = pack_oct_normal_into_u32(u32s[:head_vcount, 4], nrm_head)
            lod0_pos_sculpted = sculpted
            lod0_nrm_sculpted = nrm_head
            lod0_uv = uv_head
        else:
            # Transfer smooth delta from LOD0 by nearest neighbor so LOD1/LOD2 match LOD0 smoothly
            tree = cKDTree(lod0_pos_orig)
            _, nn = tree.query(pos_head)
            sculpted = pos_head + (lod0_pos_sculpted[nn] - lod0_pos_orig[nn])
            u32s[:head_vcount, 4] = pack_oct_normal_into_u32(u32s[:head_vcount, 4], lod0_nrm_sculpted[nn])

        if mname == "body":
            lod0_pos_orig = pos_head.copy()

        # Write sculpted positions and packed normals back into vb_raw
        arr_f = np.frombuffer(vb_raw, dtype=np.float32).reshape(vcount, 7)
        arr_f[:head_vcount, :3] = sculpted
        arr_u = np.frombuffer(vb_raw, dtype=np.uint32).reshape(vcount, 7)
        arr_u[:head_vcount, 4] = u32s[:head_vcount, 4]

        blocks[vb_blk] = ("MVTX", bytes(vb_raw))
        vb0["m_bMeshoptCompressed"] = kv3_tool.KVValue("bool", False)

    blocks[ctrl_idx] = ("CTRL", kv3_tool.encode_kv3_v5(fmt_guid, ctrl_root, compress=True))
    out_bytes = kv3_tool.build_resource(hdr_ver, res_ver, blocks)
    os.makedirs(os.path.dirname(OUT_VMDL), exist_ok=True)
    with open(OUT_VMDL, "wb") as f:
        f.write(out_bytes)
    print("Wrote sculpted VMDL:", OUT_VMDL)

    # Verify with Source2Viewer-CLI --test --test_loader --test_gltf
    cmd_test = [
        S2V_CLI, "-i", OUT_VMDL, "--test", "--test_loader", "--test_gltf",
        "--game", DEADLOCK_GAME_DIR,
    ]
    res_test = subprocess.run(cmd_test, capture_output=True, text=True)
    print("S2V --test returncode:", res_test.returncode)
    print(res_test.stdout.strip())
    if res_test.stderr.strip():
        print("S2V stderr:", res_test.stderr.strip())
    if res_test.returncode != 0:
        raise RuntimeError("Source2Viewer-CLI verification failed!")

    # Export OUT_GLB
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd_exp = [
            S2V_CLI, "-i", OUT_VMDL, "-o", tmp,
            "--gltf_export_format", "glb", "--gltf_mesh_list", "body",
            "--game", DEADLOCK_GAME_DIR,
        ]
        res_exp = subprocess.run(cmd_exp, capture_output=True, text=True)
        if res_exp.returncode != 0:
            raise RuntimeError(f"GLB export failed: {res_exp.stdout}\n{res_exp.stderr}")
        glbs = [fn for fn in os.listdir(tmp) if fn.lower().endswith(".glb")]
        assert glbs, f"No GLB exported in {tmp}: {os.listdir(tmp)}"
        shutil.copyfile(os.path.join(tmp, glbs[0]), OUT_GLB)
    print("Exported sculpted GLB:", OUT_GLB)

    return lod0_pos_sculpted, lod0_nrm_sculpted, lod0_uv, glb_head_tris


def render_comparison_sheet() -> None:
    """Render side-by-side comparison sheet: 3 real Biris photos vs Front, 3/4, and Side Profile 3D renders."""
    prims = preview_3d.load_glb(OUT_GLB)
    # Slice head + eye vertex arrays to [0..5104] so render_view frames the head tightly
    head_m, hp, hn, hu, hi = prims[0]
    eye_m, ep, en, eu, ei = prims[1]
    head_Eye = [
        ("kelvin_explorer_head", hp[:5104], hn[:5104], hu[:5104], hi),
        ("kelvin_explorer_eye",  ep[:5104], en[:5104], eu[:5104], ei),
    ]

    h_tex = np.asarray(Image.open(OUT_TEX_COLOR_RGB).convert("RGB"), dtype=np.float32)
    e_tex = np.asarray(Image.open(OUT_TEX_EYE).convert("RGB"), dtype=np.float32)
    texs = {"kelvin_explorer_head": h_tex, "kelvin_explorer_eye": e_tex}

    tgt = [0.0, 88.0 * 0.0254, 1.5 * 0.0254]
    r_front = preview_3d.render_view(head_Eye, texs, 0, -4, 512, 512, target=tgt, scale_mul=1.22)
    r_34 = preview_3d.render_view(head_Eye, texs, 32, -4, 512, 512, target=tgt, scale_mul=1.22)
    r_side = preview_3d.render_view(head_Eye, texs, 82, -4, 512, 512, target=tgt, scale_mul=1.22)

    def fit_photo(path: str, size: int = 512) -> Image.Image:
        im = Image.open(path).convert("RGB")
        w, h = im.size
        # Center-crop upper portrait if tall vertical photo
        if h > w:
            top = int(h * 0.05) if "profile" in path else int(h * 0.12)
            im = im.crop((0, top, w, min(h, top + w)))
        return im.resize((size, size), Image.Resampling.LANCZOS)

    p_front = fit_photo(REF_FRONT)
    p_car = fit_photo(REF_CAR)
    p_prof = fit_photo(REF_PROFILE)

    sheet = Image.new("RGB", (1536, 1024))
    sheet.paste(p_front, (0, 0))
    sheet.paste(p_car, (512, 0))
    sheet.paste(p_prof, (1024, 0))
    sheet.paste(r_front, (0, 512))
    sheet.paste(r_34, (512, 512))
    sheet.paste(r_side, (1024, 512))

    dr = ImageDraw.Draw(sheet)
    labels = [
        ("REF: FRONT (biris_1)", (12, 10)),
        ("REF: 3/4 (biris_3)", (524, 10)),
        ("REF: PROFILE (biris_2)", (1036, 10)),
        ("3D BIRIS v2: FRONT (yaw=0)", (12, 522)),
        ("3D BIRIS v2: 3/4 (yaw=32)", (524, 522)),
        ("3D BIRIS v2: SIDE (yaw=82)", (1036, 522)),
    ]
    for lbl, (lx, ly) in labels:
        dr.rectangle([lx - 4, ly - 2, lx + 210, ly + 18], fill=(0, 0, 0))
        dr.text((lx, ly), lbl, fill=(255, 220, 120))

    os.makedirs(os.path.dirname(OUT_COMPARISON), exist_ok=True)
    sheet.save(OUT_COMPARISON)
    print("Saved comparison sheet:", OUT_COMPARISON)


def pack_all_vtex() -> None:
    """Pack color, normal, ao, and hazel eye textures into Source 2 .vtex_c."""
    specs = [
        ("kelvin_1001_color_png_1af20abd.vtex_c", OUT_TEX_COLOR, True),
        ("kelvin_1001_normal_png_f6195359.vtex_c", OUT_TEX_NORMAL, False),
        ("kelvin_1001_ao_png_12fd5980.vtex_c", OUT_TEX_AO, False),
        ("kelvin_1004_color_png_8e0b48e5.vtex_c", OUT_TEX_EYE, True),
    ]
    for vtex_name, src_png, srgb in specs:
        tpl = os.path.join(VANILLA_MAT_RAW, vtex_name)
        out = os.path.join(OUT_VTEX_DIR, vtex_name)
        vtex_packer.pack_vtex_file(tpl, src_png, out, srgb=srgb)
        print(f"Packed {vtex_name} (srgb={srgb})")


def main() -> None:
    pos_s2, nrm_s2, uv, tris = write_sculpted_vmdl_and_export_glb()
    build_biris_textures(pos_s2, nrm_s2, uv, tris)
    render_comparison_sheet()
    pack_all_vtex()


if __name__ == "__main__":
    main()
