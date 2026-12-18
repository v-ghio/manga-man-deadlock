"""Skill 1's grenade as a real ripe mango: the canister in models/abilities/kelvin_fx_bomb_model.vmdl_c becomes a mango
of the same size (the shape family of the backpack mango, mango_pack_geom.Fruit) with a short woody stalk and one
long leaf. The projectile and the aiming preview both draw this model, so both change.

The bomb model is the small old-style kind: one mesh, no bones, and its vertex and index buffers live together in
one MBUF (VBIB) block. write_model() swaps those buffers for the mango's and keeps the rest. The mango is built in the
model's own space (Source 2 units, z up) with the middle of the fruit on the origin, so it spins true in the air.

The texture reuses the backpack's UV layout (mango_pack_geom's patches in a 2048 x 2048 map), so the painters in
mango_pack_paint.py fill it: a ripe skin with a red blush and only a hint of "passada", the stalk and a fresh leaf.
The mango gets its own material (kelvin_mango_grenade.vmat), because kelvin_mango_bomb.vmat also paints the gun's
bullets.
"""

from __future__ import annotations

import copy
import math
import struct

import numpy as np

import kv3_tool
import mango_pack_geom as mg
import mango_pack_paint as mp
from build_pinocchio_gun import encode_tangent_frame

MATERIAL = "models/abilities/materials/kelvin_mango_grenade.vmat"
COLOR_TEXTURE = "models/abilities/materials/kelvin_mango_grenade_color.vtex"

LENGTH = 14.5  # units (1 unit = 2.54 cm): the canister is 14.3 tall and 10.6 wide
PLUMP = 1.0
FLAT = 0.86
ROTTEN = 0.12  # just a hint of the "passada" joke: a couple of small bruises
SKIN_SEED = 33
STALK_LENGTH = 1.5
STALK_RADII = (0.34, 0.24)
LEAF_LENGTH = 10.5
LEAF_WIDTH = 2.3
DETAIL = dict(rings=36, sides=44, stalk_sides=9, stalk_n=4, leaf_rows=14, leaf_cols=6)
UV_DENSITY_SCALE = 0.958  # as in build_mango_pack.py


def _fruit() -> mg.Fruit:
    # stalk end up (+z), belly towards +x
    return mg.Fruit(top=(0.0, 0.0, 0.0), hang=(0.0, 0.0, -1.0), belly=(1.0, 0.0, 0.0), length=LENGTH, plump=PLUMP,
                    flat=FLAT)


def build_parts() -> dict:
    """The mango, its stalk and leaf, in model units, centred on the origin."""
    fr = _fruit()
    mesh = mg._Mesh()
    mg._fruit_mesh(mesh, fr, DETAIL["rings"], DETAIL["sides"])
    up = -fr.a  # out of the stalk end
    t0 = fr.top - fr.a * 0.15
    pts = mg._catmull([t0 + fr.a * 0.35, t0 + up * STALK_LENGTH * 0.5 + fr.b * 0.12,
                       t0 + up * STALK_LENGTH + fr.b * 0.35 + fr.c * 0.1], DETAIL["stalk_n"])
    radii = np.linspace(*STALK_RADII, len(pts))
    _, tng, ns, bs = mg._tube(mesh, pts, radii, DETAIL["stalk_sides"], mg.STALK_RECT, "stalk", along_x=False)
    mg._cap(mesh, pts[-1], tng[-1], ns[-1], bs[-1], radii[-1], DETAIL["stalk_sides"], mg.CAP_RECT, "cap")
    tip = pts[-1]
    d = mg._n(-up * 0.15 + fr.b * 0.55 + fr.c * 0.8)  # out to the side, a little down along the fruit
    mg._leaf(mesh, tip - d * 0.15, d, mg._n(up + fr.b * 0.3), LEAF_LENGTH, LEAF_WIDTH, mg.LEAF_RECTS[0], "leaf0",
             DETAIL["leaf_rows"], DETAIL["leaf_cols"], droop=0.6, fold=0.25)
    pos = np.vstack(mesh.pos)
    nrm = np.vstack(mesh.nrm)
    uv = np.vstack(mesh.uv)
    tris = np.vstack(mesh.tris)
    part = np.array(mesh.part)
    skin = part == "skin"
    centre = (pos[skin].min(0) + pos[skin].max(0)) / 2  # the fruit's middle, not the leaf's
    pos = pos - centre
    tan, tw = mg._tangents(pos, uv, tris, nrm)
    return {"pos": pos, "nrm": nrm, "tan": tan, "tan_w": tw, "uv": uv, "tris": tris, "part": part, "fruit": fr}


def paint_colour() -> np.ndarray:
    """Colour map (2048 x 2048 RGBA uint8, alpha 0 like the outfit material's colour maps)."""
    S = mg.TEX_SIZE
    tex = np.empty((S, S, 3), np.float32)
    tex[:] = mp.C(236, 150, 50)
    rough = np.zeros((S, S), np.float32)
    (x0, y0, x1, y1), fu, fv = mp._patch_grid(mg.SKIN_RECT)
    out = np.zeros((y1 - y0, x1 - x0, 3), np.float32)
    for r in mp._rows(y1 - y0):
        c, _ = mp.skin_colour(fu[r].ravel(), fv[r].ravel(), seed=SKIN_SEED, blush_at=0.08, ripe=1.0, rotten=ROTTEN)
        out[r] = c.reshape(-1, x1 - x0, 3)
    tex[y0:y1, x0:x1] = out
    mp.paint_leaves(tex, rough)
    mp.paint_stalk(tex, rough)
    return np.dstack([np.clip(tex * 255.0, 0, 255), np.zeros((S, S))]).astype(np.uint8)


# ---- the model's MBUF (VBIB) block ----------------------------------------------------------------------------
_HDR = struct.Struct("<IHHIIII")  # count, element size, flags, attribute offset, attribute count, data offset, size


def _read_vbib(block: bytes):
    vb_off, vb_n, ib_off, ib_n = struct.unpack_from("<4I", block, 0)
    if vb_n != 1 or ib_n != 1:
        raise RuntimeError(f"Expected one vertex and one index buffer, found {vb_n} and {ib_n}")

    def one(pos):
        cnt, size, flags, a_off, a_n, d_off, total = _HDR.unpack_from(block, pos)
        attrs = block[pos + 8 + a_off: pos + 8 + a_off + 56 * a_n]
        data = block[pos + 16 + d_off: pos + 16 + d_off + total]
        return dict(count=cnt, size=size, flags=flags, attrs=attrs, n_attrs=a_n, data=data)

    return one(0 + vb_off), one(8 + ib_off)


def _write_vbib(vb: dict, ib: dict) -> bytes:
    """Same layout as the compiler's: header, both buffer headers, the vertex attributes, then the two data blocks
    (uncompressed, so the total size is count x element size)."""
    hdr_end = 16 + 24 + 24
    vb_attr = hdr_end
    vb_data = vb_attr + len(vb["attrs"])
    ib_attr = vb_data + len(vb["data"])
    ib_data = ib_attr + len(ib["attrs"])
    out = bytearray(ib_data + len(ib["data"]))
    struct.pack_into("<4I", out, 0, 16 - 0, 1, 40 - 8, 1)
    for pos, b, a_at, d_at in ((16, vb, vb_attr, vb_data), (40, ib, ib_attr, ib_data)):
        a_rel = a_at - (pos + 8) if b["n_attrs"] else 0  # the compiler writes 0 when there are no attributes
        _HDR.pack_into(out, pos, b["count"], b["size"], 0, a_rel, b["n_attrs"], d_at - (pos + 16), len(b["data"]))
        out[a_at:a_at + len(b["attrs"])] = b["attrs"]
        out[d_at:d_at + len(b["data"])] = b["data"]
    return bytes(out)


def _attr_layout(attrs: bytes, n: int) -> dict:
    out = {}
    for j in range(n):
        a = attrs[56 * j: 56 * (j + 1)]
        name = a[:32].split(b"\0")[0].decode()
        _si, fmt, off = struct.unpack_from("<iII", a, 32)
        out[name] = (fmt, off)
    return out


def _uv_density(p: dict) -> float:
    p0, p1, p2 = (p["pos"][p["tris"][:, k]] for k in range(3))
    wa = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum()
    e1 = p["uv"][p["tris"][:, 1]] - p["uv"][p["tris"][:, 0]]
    e2 = p["uv"][p["tris"][:, 2]] - p["uv"][p["tris"][:, 0]]
    ua = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
    return float(UV_DENSITY_SCALE * math.sqrt(wa / max(ua, 1e-12)))


def write_model(raw_path: str, out_path: str, material: str = MATERIAL, parts: dict | None = None,
                name: str | None = None, draws: list[tuple[dict, str]] | None = None) -> dict:
    """Swap the canister mesh in kelvin_fx_bomb_model.vmdl_c for the mango (or for `parts`, a mesh laid out like
    build_parts()'s), point it at `material`. With `name` the result is a new model (its m_name is set to it).

    `draws`, a list of (parts, material), makes one draw call per entry instead, drawn in that order; they share the
    model's buffers (each with its own range of vertices and indices)."""
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(open(raw_path, "rb").read())
    blocks = list(blocks)
    names = [t for t, _ in blocks]
    mb_i, md_i = names.index("MBUF"), names.index("MDAT")
    vb, ib = _read_vbib(blocks[mb_i][1])
    lay = _attr_layout(vb["attrs"], vb["n_attrs"])
    # POSITION float3, TEXCOORD snorm16 x2, packed normal/tangent u32 (DXGI 6, 37, 42), as in the vanilla canister
    if vb["size"] != 20 or lay != {"POSITION": (6, 0), "TEXCOORD": (37, 12), "NORMAL": (42, 16)} or ib["size"] != 2:
        raise RuntimeError(f"{raw_path}: unexpected vertex layout {vb['size']} {lay} / index size {ib['size']}")

    if draws is None:
        draws = [(parts if parts is not None else build_parts(), material)]
    recs, idxs, ranges = [], [], []
    v0 = i0 = 0
    for p, _mat in draws:
        rec = np.zeros(len(p["pos"]), dtype=[("p", "<f4", 3), ("uv", "<i2", 2), ("f", "<u4")])
        rec["p"] = p["pos"]
        rec["uv"] = np.clip(np.round(p["uv"] * 32767), -32767, 32767)
        rec["f"] = encode_tangent_frame(p["nrm"], p["tan"], p["tan_w"])
        if len(rec) > 65535:
            raise RuntimeError("Too many vertices for 16-bit indices")
        idx = p["tris"].ravel().astype(np.uint16)  # relative to the draw call's first vertex (m_nBaseVertex)
        recs.append(rec)
        idxs.append(idx)
        ranges.append((v0, len(rec), i0, len(idx)))
        v0 += len(rec)
        i0 += len(idx)
    rec = np.concatenate(recs)
    idx = np.concatenate(idxs)
    vb = dict(vb, count=len(rec), data=rec.tobytes())
    ib = dict(ib, count=len(idx), data=idx.tobytes())
    blocks[mb_i] = ("MBUF", _write_vbib(vb, ib))

    fg, _v, _cm, mdat = kv3_tool.decode_kv3(blocks[md_i][1])
    so = mdat.value["m_sceneObjects"].value[0].value
    dcs = so["m_drawCalls"].value
    if len(dcs) != 1:
        raise RuntimeError(f"Expected one draw call, found {len(dcs)}")
    template = dcs[0]
    old_mat = template.value["m_material"].value
    new_dcs = []
    for (p, mat), (vbase, vcount, istart, icount) in zip(draws, ranges):
        kv = copy.deepcopy(template)
        dc = kv.value
        dc["m_material"].value = mat
        dc["m_nBaseVertex"].value = vbase
        dc["m_nVertexCount"].value = vcount
        dc["m_nStartIndex"].value = istart
        dc["m_nIndexCount"].value = icount
        dc["m_flUvDensity"].value = _uv_density(p)
        new_dcs.append(kv)
    so["m_drawCalls"].value = new_dcs
    all_pos = np.vstack([p["pos"] for p, _ in draws])
    for key, val in (("m_vMinBounds", all_pos.min(0)), ("m_vMaxBounds", all_pos.max(0))):
        for e, x in zip(so[key].value, val):
            e.value = float(x)
    blocks[md_i] = ("MDAT", kv3_tool.encode_kv3_v5(fg, mdat, compress=True))

    materials = list(dict.fromkeys(mat for _, mat in draws))
    for i, (bt, bd) in enumerate(blocks):
        if bt == "RERL":
            refs = [(rid, path) for rid, path in kv3_tool.parse_rerl(bd) if path.lower() != old_mat.lower()]
            have = {path.lower() for _, path in refs}
            refs += [(kv3_tool.murmurhash64b(m.lower().encode("utf-8"), 0xEDABCDEF), m) for m in materials
                     if m.lower() not in have]
            blocks[i] = ("RERL", kv3_tool.build_rerl(sorted(refs, key=lambda r: r[1].lower())))
        elif bt == "DATA" and name:
            fg2, _v2, _cm2, data = kv3_tool.decode_kv3(bd)
            if data.vtype == "object" and "m_name" in data.value:
                data.value["m_name"] = kv3_tool.KVValue("str", name, data.value["m_name"].flag)
                blocks[i] = ("DATA", kv3_tool.encode_kv3_v5(fg2, data, compress=True))
    with open(out_path, "wb") as f:
        f.write(kv3_tool.build_resource(hdr_ver, res_ver, blocks))
    return {"vertices": len(rec), "triangles": len(idx) // 3, "old_material": old_mat, "draw_calls": len(new_dcs)}
