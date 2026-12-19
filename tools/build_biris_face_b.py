"""Face B ("Bigodao") for Biris: sculpt Kelvin's head and paint its textures, with no photos.

The head starts from the vanilla model (extracted/raw/.../kelvin.vmdl_c) and gets:
  1. the v1 sculpt (model_biris_face_v2.sculpt_head_vertices and smooth_sculpted_zones), which made Kelvin human;
  2. face B (biris_face_b.py): a shorter, wider lower face, fuller cheeks, no hair-cap ledge, a pointed goatee with
     volume, the left brow raised and a smirk on the left.
All three body meshes (body, body_lod1, body_lod2) are sculpted; the lower LODs follow LOD0 by nearest vertex. The
result is written to build/.../kelvin.vmdl_c, so this step resets the model: the Pinocchio gun, the mango backpack
and the hair (build_biris_hair.py) are put back by the steps after it.

Textures (work/textures, packed into the mod by pack_character.py):
  kelvin_1001_color_biris.png (+ _rgb.png), kelvin_1001_normal_biris.png, kelvin_1001_ao_biris.png: the skin,
  freckles, brows, ginger goatee, the short faded hair line, and the hair's own texture patches in the parts of the
  scalp that the hair covers; kelvin_1004_color_hazel.png: hazel eyes.
  The normal map is written the way the game reads it (hemi-octahedral normal in RG, roughness in B, see
  biris_face_b.xyz_to_hemioct); Source2Viewer decompiles it to an XYZ normal with the roughness in alpha.
The hair and mustache geometry for every LOD goes to work/uvs/biris_hair_b.npz for build_biris_hair.py.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS_DIR)

import config  # noqa: E402
import kv3_tool  # noqa: E402
import biris_face_b as fb  # noqa: E402
from model_biris_face_v2 import (  # noqa: E402
    pack_oct_normal_into_u32,
    rasterize_3d_uv_maps,
    recompute_welded_normals,
    sculpt_head_vertices,
    smooth_sculpted_zones,
    smoothstep,
)
from build_pinocchio_gun import read_buffer, read_indices  # noqa: E402
from mango_pack_geom import _tangents  # noqa: E402

VANILLA_VMDL = os.path.join(config.RAW_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
OUT_VMDL = os.path.join(config.BUILD_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
MAT_DEC = os.path.join(config.DEC_DIR, "models", "heroes_staging", "kelvin", "materials")
HAIR_NPZ = os.path.join(config.UV_DIR, "biris_hair_b.npz")
OUT_GLB = os.path.join(config.UV_DIR, "kelvin_biris_v2.glb")  # the name preview_3d.render_kelvin_sheet looks for

BODY_LODS = {"body": 0, "body_lod1": 1, "body_lod2": 2}
VERTEX = np.dtype([("p", "<f4", 3), ("uv", "<f2", 2), ("f", "<u4"), ("bi", "u1", 4), ("bw", "u1", 4)])
RES = 2048


def out_paths(tex_dir: str) -> dict:
    return {
        "color": os.path.join(tex_dir, "kelvin_1001_color_biris.png"),
        "color_rgb": os.path.join(tex_dir, "kelvin_1001_color_biris_rgb.png"),
        "normal": os.path.join(tex_dir, "kelvin_1001_normal_biris.png"),
        "ao": os.path.join(tex_dir, "kelvin_1001_ao_biris.png"),
        "eye": os.path.join(tex_dir, "kelvin_1004_color_hazel.png"),
    }


# ---- model ----------------------------------------------------------------------------------------------------------
def read_body_meshes(blocks: list) -> tuple[int, bytes, object, dict]:
    ctrl_i = next(i for i, (t, _) in enumerate(blocks) if t == "CTRL")
    fmt_guid, _, _, ctrl = kv3_tool.decode_kv3(blocks[ctrl_i][1])
    meshes = {}
    for mesh_kv in ctrl.value["embedded_meshes"].value:
        mv = mesh_kv.value
        name = mv["m_Name"].value
        if name not in BODY_LODS:
            continue
        vb, ib = mv["m_vertexBuffers"].value[0].value, mv["m_indexBuffers"].value[0].value
        if vb["m_nElementSizeInBytes"].value != VERTEX.itemsize:
            raise RuntimeError(f"{name}: unexpected vertex size {vb['m_nElementSizeInBytes'].value}")
        raw = read_buffer(blocks[vb["m_nBlockIndex"].value][1], vb)
        if raw is None:
            raise RuntimeError(f"{name}: the vertex buffer is zstd-packed: run  pip install zstandard")
        verts = np.frombuffer(raw, VERTEX, vb["m_nElementCount"].value).copy()
        idx = read_indices(blocks[ib["m_nBlockIndex"].value][1], ib)
        _, _, _, mdat = kv3_tool.decode_kv3(blocks[mv["m_nDataBlock"].value][1])
        dc = mdat.value["m_sceneObjects"].value[0].value["m_drawCalls"].value[0].value
        if "kelvin_explorer_head" not in dc["m_material"].value:
            raise RuntimeError(f"{name}: the first draw call is not the head ({dc['m_material'].value})")
        h0, h1 = dc["m_nAppliedIndexOffset"].value, dc["m_nVertexCount"].value
        st, cnt = dc["m_nStartIndex"].value, dc["m_nIndexCount"].value
        tris = idx[st: st + cnt].reshape(-1, 3)
        if h0 != 0 or tris.min() < h0 or tris.max() >= h1:
            raise RuntimeError(f"{name}: the head's vertices are not the first {h1} of the buffer")
        meshes[name] = dict(kv=mv, vb=vb, verts=verts, head=h1, tris=tris)
    if sorted(meshes) != sorted(BODY_LODS):
        raise RuntimeError(f"Body meshes found: {sorted(meshes)}; expected {sorted(BODY_LODS)}")
    return ctrl_i, fmt_guid, ctrl, meshes


def sculpt_face_b(van_s2: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> dict:
    """LOD0 head: vanilla -> v1 -> face B. Positions and normals in Source 2 inches and glTF metres."""
    v1_s2 = smooth_sculpted_zones(van_s2, sculpt_head_vertices(van_s2, uv), tris, uv)
    n_v1_s2 = recompute_welded_normals(v1_s2, tris)
    v1 = fb.s2_to_glb(v1_s2)
    base = fb.base_shape(v1, fb.SHAPE)
    n0 = fb.weld_normals(v1, tris)
    nw = fb.weld_normals(base, tris)
    w = fb.vertex_beard_weights(base, nw, tris, fb.BEARD, fb.PAINT["seed"])
    final = base + nw * (fb.BEARD_DISPLACE * w * fb.beard_profile(base))[:, None]
    final = fb.expression(final, **fb.EXPRESSION)
    n = fb.s2_to_glb(n_v1_s2, scale=False) + (fb.weld_normals(final, tris) - n0)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return dict(v1_s2=v1_s2, n_v1_s2=n_v1_s2, base=base, base_nrm=nw, final=final, final_nrm=n,
                final_s2=fb.glb_to_s2(final), final_nrm_s2=fb.glb_to_s2(n, scale=False))


def write_model(vanilla_path: str, out_path: str) -> dict:
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(open(vanilla_path, "rb").read())
    blocks = list(blocks)
    ctrl_i, fmt_guid, ctrl, meshes = read_body_meshes(blocks)
    m0 = meshes["body"]
    hv = m0["head"]
    van0 = m0["verts"]["p"][:hv].astype(np.float64)
    uv0 = m0["verts"]["uv"][:hv].astype(np.float64)
    t = time.time()
    sc = sculpt_face_b(van0, uv0, m0["tris"])
    print(f"Sculpted the LOD0 head ({hv} vertices) in {time.time() - t:.1f}s")
    tree = cKDTree(van0)
    for name, m in meshes.items():
        h = m["head"]
        verts = m["verts"]
        if name == "body":
            new_p, new_n = sc["final_s2"], sc["final_nrm_s2"]
        else:
            _, nn = tree.query(verts["p"][:h].astype(np.float64))
            new_p = verts["p"][:h] + (sc["final_s2"][nn] - van0[nn])
            new_n = sc["final_nrm_s2"][nn]
        verts["p"][:h] = new_p
        verts["f"][:h] = pack_oct_normal_into_u32(verts["f"][:h], new_n)
        vb = m["vb"]
        blocks[vb["m_nBlockIndex"].value] = ("MVTX", verts.tobytes())
        vb["m_bMeshoptCompressed"].value = False
        vb["m_bCompressedZSTD"].value = False
        print(f"  {name}: head vertices 0..{h} sculpted")
    blocks[ctrl_i] = ("CTRL", kv3_tool.encode_kv3_v5(fmt_guid, ctrl, compress=True))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(kv3_tool.build_resource(hdr_ver, res_ver, blocks))
    print("Wrote:", out_path)
    sc.update(uv=uv0, tris=m0["tris"], van_s2=van0)
    return sc


# ---- textures -------------------------------------------------------------------------------------------------------
def v1_base_maps(van_col, van_nrm, van_ao, v1_s2, n_v1_s2, uv, tris) -> dict:
    """The photo-free parts of the v1 head textures (model_biris_face_v2.build_biris_textures): teeth and gums, the
    mango-orange / green goggle straps, the flattened normal map and the lighter AO where Kelvin had his beard."""
    pos_map, _, valid, valid_strict = rasterize_3d_uv_maps(v1_s2, n_v1_s2, uv, tris, res=RES)
    px_x, px_y, px_z = pos_map[..., 0], pos_map[..., 1], pos_map[..., 2]
    ay = np.abs(px_y)
    uu = np.linspace(0.0, 1.0, RES, dtype=np.float32)[None, :]
    vv = np.linspace(0.0, 1.0, RES, dtype=np.float32)[:, None]
    is_ear = (px_z < 89.4) & (uu > 0.815) & ((vv < 0.162) | ((vv > 0.665) & (vv < 0.840)))
    is_teeth = (px_z < 86.2) & (((uu > 0.790) & (uu < 0.930) & (vv > 0.168) & (vv < 0.270))
                                | ((uu > 0.790) & (uu < 0.816) & (vv > 0.380) & (vv < 0.510)))
    is_strap = ((uu < 0.290) & (vv > 0.105) & (vv < 0.228) & (~valid_strict)) | (
        (uu > 0.605) & (uu < 0.905) & (vv > 0.165) & (vv < 0.305) & (~is_teeth) & (~valid_strict))

    rng = np.random.default_rng(42)
    rng.normal(0.0, 1.0, (RES, RES))  # (v2's fine strand noise, drawn first)
    strand_coarse = cv2.GaussianBlur(rng.normal(0.0, 1.0, (RES, RES)).astype(np.float32), (5, 25), 0)

    z_stache_c = 85.46 - 0.26 * smoothstep(0.3, 1.50, ay)
    w_stache = np.clip(smoothstep(0.16, 0.30, ay) * smoothstep(1.58, 1.24, ay) * np.exp(-((px_z - z_stache_c) / 0.22) ** 2)
                       * smoothstep(3.8, 4.35, px_x) * 1.25, 0.0, 1.0)
    w_lips = np.exp(-((px_z - 84.94) / 0.18) ** 2) * smoothstep(1.06, 0.72, ay) * smoothstep(4.1, 4.55, px_x)
    w_soul = smoothstep(0.32, 0.14, ay) * np.exp(-((px_z - 84.22) / 0.19) ** 2) * smoothstep(4.0, 4.45, px_x)
    t_side = smoothstep(0.95, 2.2, ay) * smoothstep(3.8, 0.8, px_x)
    z_trim_top = 83.42 + 0.92 * t_side + 0.06 * strand_coarse
    z_trim_bot = 81.65 + 1.45 * smoothstep(3.0, 0.4, px_x)
    w_goatee = np.clip(smoothstep(z_trim_top + 0.18, z_trim_top - 0.14, px_z) * smoothstep(z_trim_bot - 0.15, z_trim_bot + 0.22, px_z)
                       * smoothstep(0.20, 0.95, px_x) * (~is_ear) * (~is_teeth), 0.0, 1.0)
    z_hair = 90.65 + 0.16 * np.sin(px_y * 2.1 + 0.5) + 0.24 * np.clip(ay / 2.2, 0.0, 1.5) ** 2
    w_hair = np.clip(np.maximum.reduce([smoothstep(z_hair - 0.35, z_hair + 0.35, px_z),
                                        smoothstep(0.2, -1.0, px_x) * smoothstep(83.5, 84.5, px_z),
                                        smoothstep(1.50, 0.70, px_x) * smoothstep(85.8, 86.8, px_z) * smoothstep(2.6, 3.2, ay)]),
                     0.0, 1.0) * (~is_ear) * (~is_teeth)

    # normal map: Kelvin's beard and wrinkles flattened on the lower face and the brow
    shaved = (smoothstep(87.9, 87.2, px_z) * smoothstep(0.0, 1.5, px_x) * (1.0 - np.maximum.reduce([w_goatee, w_stache, w_soul, w_lips]))
              * (1.0 - w_hair) * (~is_ear) * (~is_teeth))
    shaved = shaved * (1.0 - 0.85 * smoothstep(0.95, 0.55, ay) * smoothstep(86.0, 86.5, px_z))
    brow_smooth = smoothstep(2.2, 0.4, ay) * np.exp(-((px_z - 89.65) / 0.70) ** 2) * smoothstep(3.0, 4.0, px_x)
    flat = np.clip(0.86 * shaved + 0.80 * brow_smooth + np.maximum(w_goatee, w_stache) * 0.55, 0.0, 0.90)
    nrm = van_nrm[..., :3].astype(np.float32)
    nrm = nrm * (1.0 - flat[..., None]) + np.array([128.0, 128.0, 255.0], np.float32) * flat[..., None]

    # AO: lighter where the beard was, under the eyes and on the brow
    undereye = smoothstep(0.95, 0.50, np.abs(ay - 1.45)) * np.exp(-((px_z - 88.25) / 0.45) ** 2) * smoothstep(3.1, 3.8, px_x)
    lift = np.clip(0.85 * shaved + 0.78 * brow_smooth + 0.55 * undereye + 0.55 * np.maximum(w_goatee, w_stache), 0.0, 0.88)
    ao = van_ao[..., 0].astype(np.float32) * (1.0 - lift) + 232.0 * lift

    col = van_col[..., :3].astype(np.float32).copy()
    teeth = is_teeth & (vv < 0.225)
    col[teeth] = (218.0, 208.0, 195.0)
    col[is_teeth & ~teeth] = (145.0, 78.0, 74.0)
    blue = is_strap & (col[..., 2] > col[..., 0] + 45) & (col[..., 1] < 140)
    col[is_strap] = (245.0, 118.0, 18.0)
    col[blue] = (38.0, 118.0, 36.0)
    col[(~valid) & (~is_strap) & (~is_teeth) & (~is_ear)] = fb.SKIN
    return dict(color=col, normal=nrm, ao=ao / 255.0, teeth=is_teeth)


def paint_textures(sc: dict, mat_dec: str, paths: dict) -> dict:
    def load(name):
        return np.asarray(Image.open(os.path.join(mat_dec, name)).convert("RGBA"))

    van_col = load("kelvin_1001_color_png_1af20abd.png")
    van_nrm = load("kelvin_1001_normal_png_f6195359.png")
    van_ao = load("kelvin_1001_ao_png_12fd5980.png")
    van_eye = load("kelvin_1004_color_png_8e0b48e5.png")
    for name, a in (("color", van_col), ("normal", van_nrm), ("ao", van_ao)):
        if a.shape[:2] != (RES, RES):
            raise RuntimeError(f"Vanilla head {name} texture is {a.shape[1]}x{a.shape[0]}, expected {RES}x{RES}")
    uv, tris = sc["uv"], sc["tris"]
    t = time.time()
    base = v1_base_maps(van_col, van_nrm, van_ao, sc["v1_s2"], sc["n_v1_s2"], uv, tris)
    mask, (p_base, n_base) = fb.uv_raster(uv, tris, [sc["base"], sc["base_nrm"]], res=RES)
    style = fb.StyleB()
    pt = fb.Painter(mask, p_base, n_base, base["color"], base["ao"], uv_keep=mask & base["teeth"], seed=fb.PAINT["seed"])
    col, _ = pt.compose(style, fb.BEARD, brow_raise=fb.PAINT["brow_raise"], brow_thick=fb.PAINT["brow_thick"],
                        freckle_amt=fb.PAINT["freckle_amt"], beard_color=fb.PAINT["beard_color"],
                        cheek_amt=fb.PAINT["cheek_amt"])
    ao = pt.ao()
    nrm = np.dstack([base["normal"], van_nrm[..., 3].astype(np.float32)])
    alpha = van_col[..., 3].astype(np.float32).copy()
    print(f"Painted the skin in {time.time() - t:.1f}s")

    t = time.time()
    hair = fb.build_hair(sc["final"], tris, mask, p_base, style)
    print(f"Built the hair and mustache in {time.time() - t:.1f}s; texture patches at {hair['rects'][:5]}")
    # the hair takes the forehead's AO level and colour alpha, a flat normal and a glossier roughness
    P = p_base
    fore = mask & (np.abs(P[..., 0]) < 0.03) & (P[..., 1] > 2.28) & (P[..., 1] < 2.31) & (P[..., 2] > 0.06)
    if fore.sum() < 50:
        raise RuntimeError("Could not find the forehead in the head texture")
    ao_ref = float(np.median(ao[fore]))
    nrm_ref = (128.0, 128.0, 255.0, fb.HAIR_ROUGHNESS * 255.0)
    alpha_ref = float(np.median(alpha[fore]))
    fb.paint_patches(col, ao, nrm, hair["patches"], hair["hidden"], alpha=alpha, ao_ref=ao_ref, nrm_ref=nrm_ref,
                     alpha_ref=alpha_ref)

    os.makedirs(os.path.dirname(paths["color"]), exist_ok=True)
    rgb = np.clip(np.round(col), 0, 255).astype(np.uint8)
    Image.fromarray(rgb, "RGB").save(paths["color_rgb"])
    Image.fromarray(np.dstack([rgb, np.clip(np.round(alpha), 0, 255).astype(np.uint8)]), "RGBA").save(paths["color"])
    # decompiled form (XYZ + roughness in A) -> the game's form (hemi-octahedral RG + roughness in B)
    Image.fromarray(fb.xyz_to_hemioct(nrm), "RGBA").save(paths["normal"])
    a8 = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([a8, a8, a8, van_ao[..., 3]]), "RGBA").save(paths["ao"])
    eye = fb.hazel_eye(van_eye)
    Image.fromarray(np.clip(np.round(eye), 0, 255).astype(np.uint8), "RGBA").save(paths["eye"])
    for k in ("color", "normal", "ao", "eye"):
        print("Wrote:", paths[k])
    return hair


def save_hair(hair: dict, path: str) -> None:
    out = {"rects": np.array(hair["rects"], np.int32)}
    for lod, h in hair["lods"].items():
        tan, tw = _tangents(h["pos"], h["uv"], h["tris"], h["nrm"])
        out[f"lod{lod}_pos"] = fb.glb_to_s2(h["pos"]).astype(np.float32)
        out[f"lod{lod}_nrm"] = fb.glb_to_s2(h["nrm"], scale=False).astype(np.float32)
        out[f"lod{lod}_tan"] = fb.glb_to_s2(tan, scale=False).astype(np.float32)
        out[f"lod{lod}_tan_w"] = tw.astype(np.float32)
        out[f"lod{lod}_uv"] = h["uv"].astype(np.float32)
        out[f"lod{lod}_tris"] = h["tris"].astype(np.int32)
        out[f"lod{lod}_part"] = h["part"]
        n = {k: int((h["part"] == i).sum()) for i, k in enumerate(("hair", "locks", "mustache"))}
        print(f"  LOD{lod} hair: {len(h['pos'])} vertices ({n}), {len(h['tris'])} triangles")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    print("Wrote:", path)


def verify(out_path: str, s2v: str, game_dir: str | None, glb_out: str | None) -> None:
    game = ["--game", game_dir] if game_dir else []
    res = subprocess.run([s2v, "-i", out_path, "--test", "--test_loader", "--test_gltf", *game], capture_output=True, text=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip())
        raise RuntimeError("Source2Viewer-CLI could not read the new kelvin.vmdl_c")
    if not glb_out:
        return
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [s2v, "-i", out_path, "-o", tmp, "--gltf_export_format", "glb", "--gltf_mesh_list", "body", *game]
        res = subprocess.run(cmd, capture_output=True, text=True)
        glbs = [os.path.join(r, f) for r, _, fs in os.walk(tmp) for f in fs if f.lower().endswith(".glb")]
        if res.returncode != 0 or not glbs:
            raise RuntimeError(f"GLB export failed: {res.stdout}\n{res.stderr}")
        os.makedirs(os.path.dirname(glb_out), exist_ok=True)
        shutil.copyfile(max(glbs, key=os.path.getsize), glb_out)
    print("Exported:", glb_out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vanilla", default=VANILLA_VMDL)
    ap.add_argument("--out", default=OUT_VMDL)
    ap.add_argument("--mat-dec", default=MAT_DEC, help="decompiled vanilla kelvin materials (PNG)")
    ap.add_argument("--tex-dir", default=config.TEX_DIR)
    ap.add_argument("--hair-out", default=HAIR_NPZ)
    ap.add_argument("--s2v", default=config.S2V_CLI)
    ap.add_argument("--game", default=None, help="Deadlock game/citadel folder (auto-detected if omitted)")
    ap.add_argument("--glb-out", default=OUT_GLB)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    sc = write_model(args.vanilla, args.out)
    hair = paint_textures(sc, args.mat_dec, out_paths(args.tex_dir))
    save_hair(hair, args.hair_out)
    if not args.no_verify:
        verify(args.out, args.s2v, args.game or config.find_deadlock_citadel_dir(required=False), args.glb_out)


if __name__ == "__main__":
    main()
