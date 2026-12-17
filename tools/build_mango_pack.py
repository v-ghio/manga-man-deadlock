"""Swap Kelvin's backpack for the giant mango (option M1, "manga deitada") in kelvin.vmdl_c.

Everything that hung on Kelvin's back (the log, pot, roll, ropes, straps, buckles and pendants) is one draw call of
the body meshes, with the kelvin_explorer_backpack material. For each level of detail (body, body_lod1, body_lod2)
this step drops all of those triangles and puts the mango, its stalk and leaves, and two rope loops from
mango_pack_geom.build_parts in their place. The new vertices take the old backpack's vertex slots, so the vertex
count, the other draw calls and the head sculpt (model_biris_face_v2.py) stay as they are. The mango is rigid on the
backpack_0 bone, like the log was, so it moves with the body the same way.

The backpack is always rebuilt from the vanilla model's layout (extracted/raw/.../kelvin.vmdl_c), so running this
step twice does not stack anything. Everything else is kept from build/.../kelvin.vmdl_c when that file exists (the
face sculpt and the Pinocchio nose). The result is checked with Source2Viewer-CLI.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS_DIR)

import config  # noqa: E402
import kv3_tool  # noqa: E402
import mango_pack_geom as mg  # noqa: E402
from build_pinocchio_gun import (  # noqa: E402
    _bone_index,
    _floats,
    _set_floats,
    encode_tangent_frame,
    grow_bone_box,
    read_buffer,
    read_indices,
    verify,
)

VANILLA_VMDL = os.path.join(config.RAW_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
OUT_VMDL = os.path.join(config.BUILD_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
OUT_GLB = os.path.join(config.UV_DIR, "kelvin_mango_pack.glb")

BODY_LODS = {"body": 0, "body_lod1": 1, "body_lod2": 2}
BACKPACK_MATERIAL = "kelvin_explorer_backpack"
BACKPACK_BONE = "backpack_0"
STRIDE = 28  # POSITION float3, TEXCOORD half2, NORMAL packed u32, BLENDINDICES u8 x4, BLENDWEIGHT unorm8 x4
VERTEX = np.dtype([("p", "<f4", 3), ("uv", "<f2", 2), ("f", "<u4"), ("bi", "u1", 4), ("bw", "u1", 4)])
UV_DENSITY_SCALE = 0.958  # the compiler's m_flUvDensity is about this times sqrt(world area / uv area)


def _backpack_call(mdat) -> tuple[int, dict]:
    dcs = mdat.value["m_sceneObjects"].value[0].value["m_drawCalls"].value
    hits = [(i, dc.value) for i, dc in enumerate(dcs) if BACKPACK_MATERIAL in dc.value["m_material"].value]
    if len(hits) != 1:
        raise RuntimeError(f"Expected one {BACKPACK_MATERIAL} draw call, found {len(hits)}")
    return hits[0]


def _uv_density(pos_s2: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> float:
    p0, p1, p2 = pos_s2[tris[:, 0]], pos_s2[tris[:, 1]], pos_s2[tris[:, 2]]
    wa = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum()
    e1, e2 = uv[tris[:, 1]] - uv[tris[:, 0]], uv[tris[:, 2]] - uv[tris[:, 0]]
    ua = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
    return float(UV_DENSITY_SCALE * np.sqrt(wa / max(ua, 1e-12)))


def build(vanilla_path: str, base_path: str, out_path: str) -> dict:
    _, _, van_blocks = kv3_tool.parse_resource(open(vanilla_path, "rb").read())
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(open(base_path, "rb").read())
    blocks = list(blocks)
    if [t for t, _ in blocks] != [t for t, _ in van_blocks]:
        raise RuntimeError(f"{base_path} does not have the block layout of the vanilla model")

    ctrl_i = next(i for i, (t, _) in enumerate(blocks) if t == "CTRL")
    fmt_guid, _, _, ctrl = kv3_tool.decode_kv3(blocks[ctrl_i][1])
    _, _, _, van_ctrl = kv3_tool.decode_kv3(van_blocks[ctrl_i][1])
    van_meshes = {m.value["m_Name"].value: m.value for m in van_ctrl.value["embedded_meshes"].value}

    report = {}
    for mesh_kv in ctrl.value["embedded_meshes"].value:
        mv = mesh_kv.value
        name = mv["m_Name"].value
        if name not in BODY_LODS:
            continue
        lod = BODY_LODS[name]
        van = van_meshes[name]
        vb_c, ib_c = mv["m_vertexBuffers"].value[0].value, mv["m_indexBuffers"].value[0].value
        vb_v = van["m_vertexBuffers"].value[0].value
        if vb_c["m_nElementSizeInBytes"].value != STRIDE:
            raise RuntimeError(f"{name}: unexpected vertex size {vb_c['m_nElementSizeInBytes'].value}")
        if vb_c["m_nElementCount"].value != vb_v["m_nElementCount"].value:
            raise RuntimeError(f"{name}: the vertex count differs from the vanilla model")
        vb_i, ib_i = vb_c["m_nBlockIndex"].value, ib_c["m_nBlockIndex"].value
        nv = vb_c["m_nElementCount"].value
        raw = read_buffer(blocks[vb_i][1], vb_c)
        if raw is None:
            raise RuntimeError(f"{name}: the vertex buffer is zstd-packed: run  pip install zstandard")
        verts = np.frombuffer(raw, VERTEX, nv).copy()
        idx = read_indices(blocks[ib_i][1], ib_c)

        # the backpack's slots and triangles, from the vanilla layout (the base may already hold a mango)
        _, _, _, van_mdat = kv3_tool.decode_kv3(van_blocks[van["m_nDataBlock"].value][1])
        _, van_dc = _backpack_call(van_mdat)
        slot0, slot1 = van_dc["m_nAppliedIndexOffset"].value, van_dc["m_nVertexCount"].value

        data_i = mv["m_nDataBlock"].value
        fg_m, _, _, mdat = kv3_tool.decode_kv3(blocks[data_i][1])
        dcs = mdat.value["m_sceneObjects"].value[0].value["m_drawCalls"].value
        bp_i, dc = _backpack_call(mdat)
        if (dc["m_nAppliedIndexOffset"].value, dc["m_nVertexCount"].value) != (slot0, slot1):
            raise RuntimeError(f"{name}: the backpack's vertex slots differ from the vanilla model")
        start, count = dc["m_nStartIndex"].value, dc["m_nIndexCount"].value
        if bp_i != len(dcs) - 1:
            nxt = dcs[bp_i + 1].value
            if nxt["m_nStartIndex"].value != start + count:
                raise RuntimeError(f"{name}: the draw calls' indices are not in order")

        parts = mg.build_parts(lod)
        n_new = len(parts["pos"])
        if n_new > slot1 - slot0:
            raise RuntimeError(f"{name}: the mango needs {n_new} vertices, the backpack had {slot1 - slot0}")
        p_s2 = mg.glb_to_s2(parts["pos"])
        n_s2 = mg.glb_to_s2(parts["nrm"], scale=False)
        t_s2 = mg.glb_to_s2(parts["tan"], scale=False)
        bone = _bone_index(mdat, BACKPACK_BONE)

        new = np.zeros(n_new, VERTEX)
        new["p"] = p_s2
        new["uv"] = parts["uv"].astype(np.float16)
        new["f"] = encode_tangent_frame(n_s2, t_s2, parts["tan_w"])
        new["bi"] = [bone, 0, 0, 0]
        new["bw"] = [255, 0, 0, 0]
        verts[slot0 : slot0 + n_new] = new
        # the slots left over keep the old vertices, but nothing draws them any more

        new_idx = parts["tris"].ravel() + slot0
        idx = np.concatenate([idx[:start], new_idx, idx[start + count :]])
        if idx.max() >= nv:
            raise RuntimeError(f"{name}: index out of range")

        # buffers: always written uncompressed
        blocks[vb_i] = ("MVTX", verts.tobytes())
        blocks[ib_i] = ("MIDX", idx.astype(np.uint16 if ib_c["m_nElementSizeInBytes"].value == 2 else np.uint32).tobytes())
        vb_c["m_bMeshoptCompressed"].value = False
        vb_c["m_bCompressedZSTD"].value = False
        ib_c["m_nElementCount"].value = len(idx)
        ib_c["m_bMeshoptCompressed"].value = False
        ib_c["m_bCompressedZSTD"].value = False

        # draw calls, bounds, bone box
        delta = len(new_idx) - count
        dc["m_nIndexCount"].value = len(new_idx)
        dc["m_flUvDensity"].value = _uv_density(p_s2, parts["uv"], parts["tris"])
        for later in dcs[bp_i + 1 :]:
            later.value["m_nStartIndex"].value += delta
        so = mdat.value["m_sceneObjects"].value[0].value
        _set_floats(so["m_vMinBounds"], np.minimum(_floats(so["m_vMinBounds"]), p_s2.min(0)))
        _set_floats(so["m_vMaxBounds"], np.maximum(_floats(so["m_vMaxBounds"]), p_s2.max(0)))
        grow_bone_box(mdat, bone, p_s2)
        blocks[data_i] = ("MDAT", kv3_tool.encode_kv3_v5(fg_m, mdat, compress=True))
        report[name] = (slot1 - slot0, n_new, count // 3, len(new_idx) // 3)

    if len(report) != len(BODY_LODS):
        raise RuntimeError(f"Body meshes found: {sorted(report)}; expected {sorted(BODY_LODS)}")
    blocks[ctrl_i] = ("CTRL", kv3_tool.encode_kv3_v5(fmt_guid, ctrl, compress=True))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(kv3_tool.build_resource(hdr_ver, res_ver, blocks))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vanilla", default=VANILLA_VMDL)
    ap.add_argument("--base", default=None, help="model to put the mango on (default: build/ output if present)")
    ap.add_argument("--out", default=OUT_VMDL)
    ap.add_argument("--s2v", default=config.S2V_CLI)
    ap.add_argument("--game", default=None, help="Deadlock game/citadel folder (auto-detected if omitted)")
    ap.add_argument("--glb-out", default=OUT_GLB)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    base = args.base or (args.out if os.path.isfile(args.out) else args.vanilla)
    print("Backpack layout from:", args.vanilla)
    print("Rest of the model from:", base)
    report = build(args.vanilla, base, args.out)
    for name, (s, v, t0, t1) in report.items():
        print(f"  {name}: backpack slots {s}, mango vertices {v}; triangles {t0} -> {t1}")
    print("Wrote:", args.out)
    if not args.no_verify:
        game = args.game or config.find_deadlock_citadel_dir(required=False)
        verify(args.out, args.s2v, game, args.glb_out)


if __name__ == "__main__":
    main()
