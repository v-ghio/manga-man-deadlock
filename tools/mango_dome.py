"""The ult ("Manga Gigante", the vanilla Frozen Shelter) as a double shell: from outside it is the giant mango it has
always been, and whoever stands inside it is in an arena ringed by mango trees (mango_arena_art.py).

The vanilla dome is one sphere, models/particle/aligned_sphere_fx_model.vmdl, drawn by
kelvin_ice_dome_particle_model.vpcf with ice_dome.vmat forced on it, on both sides (F_RENDER_BACKFACES): from inside
you see the back of the mango skin. The new model, MODEL, is that sphere twice, as two draw calls:
  * the inner shell, drawn first: the sphere a little smaller (INNER_SCALE) and turned inside out (normals flipped,
    triangles reversed), with its own material (INNER_MATERIAL, see build_abilities.build_skill_4) and the arena
    panorama laid out by mango_arena_art.stereo_uv. Its triangles well below the floor are left out;
  * the outer shell: the vanilla sphere as it is (the same size and texture coordinates, so the mango texture stays
    where it was) with ice_dome.vmat, which now draws front faces only.
Seen from inside, only the inner shell faces you; seen from outside, the outer shell covers the inner one. The inner
shell goes first so that, from outside, the outer shell is drawn over it.

The model is written with the grenade's small old-style model (kelvin_fx_bomb_model.vmdl_c) as the template
(mango_grenade.write_model). The sphere itself is read back from the decompiled glb of the vanilla model, which the
extraction already makes: Source2Viewer exports glTF in metres with y up, so source = (z, x, y) / 0.0254.
"""

from __future__ import annotations

import numpy as np

import mango_arena_art as ma
import mango_grenade
import mango_pack_geom as mg
import preview_3d

MODEL = "models/particle/kelvin_mango_dome_fx_model.vmdl"
VANILLA_MODEL = "models/particle/aligned_sphere_fx_model.vmdl"
OUTER_MATERIAL = "models/abilities/materials/ice_dome.vmat"
INNER_MATERIAL = "models/abilities/materials/kelvin_mango_dome_inner.vmat"
INNER_COLOR = "models/abilities/materials/kelvin_mango_dome_inner_color.vtex"
INNER_GLOW_MASK = "models/abilities/materials/kelvin_mango_dome_inner_selfillum.vtex"  # white: glows everywhere
INNER_METAL = "models/abilities/materials/kelvin_mango_dome_inner_metal.vtex"  # black: not metallic

INNER_SCALE = 0.99  # the inner shell's radius, as a fraction of the outer one
INNER_GLOW = 0.85  # self-illumination of the arena (times its own colours), so the trees never go dark
FLOOR_CUT_DEG = 100.0  # inner-shell triangles with every corner further than this below the zenith are left out
GLB_TO_SOURCE = 1.0 / 0.0254


def sphere_from_glb(glb_path: str) -> dict:
    """The vanilla sphere in model space (Source units, z up): positions, normals, texture coordinates, triangles."""
    prims = preview_3d.load_glb(glb_path)
    if not prims:
        raise RuntimeError(f"{glb_path}: no mesh")
    pos, nrm, uv, tris, base = [], [], [], [], 0
    for _name, p, n, t, ind in prims:
        pos.append(p)
        nrm.append(n)
        uv.append(t)
        tris.append(ind + base)
        base += len(p)
    p, n = np.vstack(pos), np.vstack(nrm)
    src = (np.stack([p[:, 2], p[:, 0], p[:, 1]], 1) * GLB_TO_SOURCE).astype(np.float32)
    nsrc = np.stack([n[:, 2], n[:, 0], n[:, 1]], 1).astype(np.float32)
    centre = (src.min(0) + src.max(0)) / 2
    d = src - centre
    radius = np.linalg.norm(d, axis=1)
    if radius.mean() <= 0 or radius.std() / radius.mean() > 0.03:
        raise RuntimeError(f"{glb_path}: this does not look like the sphere (radius {radius.mean():.2f} +- {radius.std():.2f})")
    nlen = np.linalg.norm(nsrc, axis=1, keepdims=True)
    radial = d / np.maximum(radius[:, None], 1e-6)
    nsrc = np.where(nlen > 0.5, nsrc / np.maximum(nlen, 1e-6), radial)
    if (np.einsum("ij,ij->i", nsrc, radial) > 0).mean() < 0.9:  # the vanilla normals point out of the sphere
        raise RuntimeError(f"{glb_path}: the sphere's normals do not point outwards")
    return {"pos": src, "nrm": nsrc.astype(np.float32), "uv": np.vstack(uv).astype(np.float32),
            "tris": np.vstack(tris).astype(np.int64), "centre": centre.astype(np.float32),
            "radius": float(radius.mean())}


def build_shells(sph: dict) -> tuple[dict, dict]:
    """(inner, outer) parts for mango_grenade.write_model."""
    pos, nrm, uv, tris, c = sph["pos"], sph["nrm"], sph["uv"], sph["tris"], sph["centre"]
    tan, tw = mg._tangents(pos, uv, tris, nrm)
    outer = {"pos": pos, "nrm": nrm, "tan": tan, "tan_w": tw, "uv": uv, "tris": tris}

    d = pos - c
    dirs = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    # the arena's frame (mango_arena_art.sample_dirs): ux = x, uy = z (up), uz = -y, as in the previews
    ux, uy, uz = dirs[:, 0], dirs[:, 2], -dirs[:, 1]
    below = uy < np.cos(np.radians(FLOOR_CUT_DEG))
    keep_tri = ~below[tris].all(1)
    used = np.unique(tris[keep_tri])
    remap = -np.ones(len(pos), np.int64)
    remap[used] = np.arange(len(used))
    in_tris = remap[tris[keep_tri][:, ::-1]]  # reversed winding: front faces look inwards
    in_pos = (c + d[used] * INNER_SCALE).astype(np.float32)
    in_nrm = (-nrm[used]).astype(np.float32)
    in_uv = ma.stereo_uv(ux[used], uy[used], uz[used])
    itan, itw = mg._tangents(in_pos, in_uv, in_tris, in_nrm)
    inner = {"pos": in_pos, "nrm": in_nrm, "tan": itan, "tan_w": itw, "uv": in_uv, "tris": in_tris}
    return inner, outer


def write_model(template_raw: str, out_path: str, glb_path: str) -> dict:
    """Write MODEL to out_path from the vanilla sphere's glb, with template_raw (kelvin_fx_bomb_model.vmdl_c)."""
    sph = sphere_from_glb(glb_path)
    inner, outer = build_shells(sph)
    rep = mango_grenade.write_model(template_raw, out_path, name=MODEL,
                                    draws=[(inner, INNER_MATERIAL), (outer, OUTER_MATERIAL)])
    rep.update(radius=sph["radius"], inner_vertices=len(inner["pos"]), outer_vertices=len(outer["pos"]),
               inner_triangles=len(inner["tris"]), outer_triangles=len(outer["tris"]))
    return rep
