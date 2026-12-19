"""Put face B's hair (tall pompadour, three glossy rolls) and waxed handlebar mustache on Kelvin in kelvin.vmdl_c.

build_biris_face_b.py makes the geometry for every level of detail (work/uvs/biris_hair_b.npz) and paints the hair's
textures into hidden parts of the head texture, so the hair uses the head's own material. This step appends the
vertices to each body mesh (body, body_lod1, body_lod2) and draws them with one more draw call, a copy of the head's
draw call. Each new vertex takes the bone weights of the nearest head vertex, so the hair and mustache move with the
head and the lip like the skin under them.

Run it after build_mango_pack.py (that step needs the body meshes' vanilla vertex count). Running it twice on the same
model is refused: build_biris_face_b.py rewrites the model from the vanilla one.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS_DIR)

import config  # noqa: E402
import kv3_tool  # noqa: E402
from build_pinocchio_gun import (  # noqa: E402
    _floats,
    _set_floats,
    encode_tangent_frame,
    grow_bone_box,
    read_buffer,
    read_indices,
    verify,
)
from build_mango_pack import _uv_density  # noqa: E402

VANILLA_VMDL = os.path.join(config.RAW_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
OUT_VMDL = os.path.join(config.BUILD_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
HAIR_NPZ = os.path.join(config.UV_DIR, "biris_hair_b.npz")
OUT_GLB = os.path.join(config.UV_DIR, "kelvin_biris_hair.glb")

BODY_LODS = {"body": 0, "body_lod1": 1, "body_lod2": 2}
HEAD_MATERIAL = "kelvin_explorer_head"
VERTEX = np.dtype([("p", "<f4", 3), ("uv", "<f2", 2), ("f", "<u4"), ("bi", "u1", 4), ("bw", "u1", 4)])


def build(vanilla_path: str, base_path: str, hair_path: str, out_path: str) -> dict:
    _, _, van_blocks = kv3_tool.parse_resource(open(vanilla_path, "rb").read())
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(open(base_path, "rb").read())
    blocks = list(blocks)
    ctrl_i = next(i for i, (t, _) in enumerate(blocks) if t == "CTRL")
    fmt_guid, _, _, ctrl = kv3_tool.decode_kv3(blocks[ctrl_i][1])
    _, _, _, van_ctrl = kv3_tool.decode_kv3(van_blocks[ctrl_i][1])
    van_meshes = {m.value["m_Name"].value: m.value for m in van_ctrl.value["embedded_meshes"].value}
    hair = np.load(hair_path)

    report = {}
    for mesh_kv in ctrl.value["embedded_meshes"].value:
        mv = mesh_kv.value
        name = mv["m_Name"].value
        if name not in BODY_LODS:
            continue
        lod = BODY_LODS[name]
        vb_c, ib_c = mv["m_vertexBuffers"].value[0].value, mv["m_indexBuffers"].value[0].value
        nv = vb_c["m_nElementCount"].value
        if vb_c["m_nElementSizeInBytes"].value != VERTEX.itemsize:
            raise RuntimeError(f"{name}: unexpected vertex size {vb_c['m_nElementSizeInBytes'].value}")
        if nv != van_meshes[name]["m_vertexBuffers"].value[0].value["m_nElementCount"].value:
            raise RuntimeError(f"{name}: this model already has extra vertices (hair?). Run build_biris_face_b.py "
                               "first: it rewrites the model from the vanilla one.")
        raw = read_buffer(blocks[vb_c["m_nBlockIndex"].value][1], vb_c)
        if raw is None:
            raise RuntimeError(f"{name}: the vertex buffer is zstd-packed: run  pip install zstandard")
        verts = np.frombuffer(raw, VERTEX, nv).copy()
        idx = read_indices(blocks[ib_c["m_nBlockIndex"].value][1], ib_c)

        data_i = mv["m_nDataBlock"].value
        fg_m, _, _, mdat = kv3_tool.decode_kv3(blocks[data_i][1])
        so = mdat.value["m_sceneObjects"].value[0].value
        dcs = so["m_drawCalls"].value
        heads = [dc for dc in dcs if HEAD_MATERIAL in dc.value["m_material"].value]
        if len(heads) != 1:
            raise RuntimeError(f"{name}: expected one {HEAD_MATERIAL} draw call, found {len(heads)}")
        head = heads[0].value
        h0, h1 = head["m_nAppliedIndexOffset"].value, head["m_nVertexCount"].value
        if any(dc.value["m_nStartIndex"].value + dc.value["m_nIndexCount"].value > len(idx) for dc in dcs):
            raise RuntimeError(f"{name}: a draw call reaches past the index buffer")

        p = hair[f"lod{lod}_pos"].astype(np.float64)
        n_new = len(p)
        if ib_c["m_nElementSizeInBytes"].value == 2 and nv + n_new > 65535:
            raise RuntimeError(f"{name}: {nv} + {n_new} hair vertices do not fit 16-bit indices")
        # bone weights of the nearest head vertex
        _, nn = cKDTree(verts["p"][h0:h1].astype(np.float64)).query(p)
        nn = nn + h0
        new = np.zeros(n_new, VERTEX)
        new["p"] = p
        new["uv"] = hair[f"lod{lod}_uv"].astype(np.float16)
        new["f"] = encode_tangent_frame(hair[f"lod{lod}_nrm"].astype(np.float64), hair[f"lod{lod}_tan"].astype(np.float64),
                                        hair[f"lod{lod}_tan_w"].astype(np.float64))
        new["bi"] = verts["bi"][nn]
        new["bw"] = verts["bw"][nn]
        verts = np.concatenate([verts, new])
        tris = hair[f"lod{lod}_tris"].astype(np.int64)
        new_idx = tris.ravel() + nv
        start = len(idx)
        idx = np.concatenate([idx, new_idx])

        # buffers: always written uncompressed
        blocks[vb_c["m_nBlockIndex"].value] = ("MVTX", verts.tobytes())
        blocks[ib_c["m_nBlockIndex"].value] = ("MIDX", idx.astype(np.uint16 if ib_c["m_nElementSizeInBytes"].value == 2 else np.uint32).tobytes())
        vb_c["m_nElementCount"].value = len(verts)
        vb_c["m_bMeshoptCompressed"].value = False
        vb_c["m_bCompressedZSTD"].value = False
        ib_c["m_nElementCount"].value = len(idx)
        ib_c["m_bMeshoptCompressed"].value = False
        ib_c["m_bCompressedZSTD"].value = False

        # one more draw call: the head's, for the new vertices and triangles
        dc = copy.deepcopy(heads[0])
        d = dc.value
        d["m_nStartIndex"].value = start
        d["m_nIndexCount"].value = len(new_idx)
        d["m_nAppliedIndexOffset"].value = nv
        d["m_nVertexCount"].value = len(verts)
        d["m_nBaseVertex"].value = 0
        d["m_flUvDensity"].value = _uv_density(p, hair[f"lod{lod}_uv"].astype(np.float64), tris)
        dcs.append(dc)

        _set_floats(so["m_vMinBounds"], np.minimum(_floats(so["m_vMinBounds"]), p.min(0)))
        _set_floats(so["m_vMaxBounds"], np.maximum(_floats(so["m_vMaxBounds"]), p.max(0)))
        for b in np.unique(new["bi"][new["bw"] > 0]):
            sel = ((new["bi"] == b) & (new["bw"] > 0)).any(1)
            grow_bone_box(mdat, int(b), p[sel])
        blocks[data_i] = ("MDAT", kv3_tool.encode_kv3_v5(fg_m, mdat, compress=True))
        report[name] = (nv, n_new, len(tris))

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
    ap.add_argument("--base", default=OUT_VMDL, help="model to put the hair on (default: the build/ output)")
    ap.add_argument("--hair", default=HAIR_NPZ)
    ap.add_argument("--out", default=OUT_VMDL)
    ap.add_argument("--s2v", default=config.S2V_CLI)
    ap.add_argument("--game", default=None, help="Deadlock game/citadel folder (auto-detected if omitted)")
    ap.add_argument("--glb-out", default=OUT_GLB)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    for path, step in ((args.base, "build_biris_face_b.py"), (args.hair, "build_biris_face_b.py")):
        if not os.path.isfile(path):
            raise SystemExit(f"Missing {path}: run {step} first")
    report = build(args.vanilla, args.base, args.hair, args.out)
    for name, (nv, n_new, nt) in report.items():
        print(f"  {name}: {nv} vertices + {n_new} hair/mustache vertices, {nt} triangles")
    print("Wrote:", args.out)
    if not args.no_verify:
        verify(args.out, args.s2v, args.game or config.find_deadlock_citadel_dir(required=False), args.glb_out)


if __name__ == "__main__":
    main()
