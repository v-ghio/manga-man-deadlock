"""Give Kelvin's gun the Pinocchio nose: add the nose, twigs, leaves and mangoes to kelvin.vmdl_c.

The gun is always rebuilt from the vanilla model (extracted/raw/.../kelvin.vmdl_c), so running this step twice does
not add a second nose. Everything else (for example the sculpted face that model_biris_face_v2.py writes) is kept
from build/.../kelvin.vmdl_c when that file exists.

For each gun level of detail (gun, gun_lod1, gun_lod2) the new pieces from pinocchio_geom.build_parts are appended
to the vertex and index buffers, rigid on weapon_bone_R, and the draw call counts, bounds and bone box are updated.
The muzzle_fx and muzzle_flash attachments move to the nose tip in every mesh, so the shots come out of the nose.
The result is checked with Source2Viewer-CLI.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS_DIR)

import config  # noqa: E402
import kv3_tool  # noqa: E402
import pinocchio_geom as pg  # noqa: E402
from model_biris_face_v2 import decode_meshopt_v1, pack_oct_normal_into_u32  # noqa: E402

VANILLA_VMDL = os.path.join(config.RAW_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
OUT_VMDL = os.path.join(config.BUILD_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
VANILLA_GLB = os.path.join(config.UV_DIR, "kelvin_mats.glb")
OUT_GLB = os.path.join(config.UV_DIR, "kelvin_pinocchio.glb")

GUN_LODS = {"gun": 0, "gun_lod1": 1, "gun_lod2": 2}
GUN_BONE = "weapon_bone_R"
MUZZLE_ATTACHMENTS = ("muzzle_fx", "muzzle_flash")
STRIDE = 24  # POSITION float3, TEXCOORD snorm16 x2, NORMAL packed u32, BLENDINDICES u8 x4


# ---- buffer codecs --------------------------------------------------------------------------------
def _zstd_decompress(data: bytes) -> bytes | None:
    try:
        import zstandard
    except ImportError:
        return None
    return zstandard.ZstdDecompressor().decompress(data, max_output_size=64 << 20)


def decode_meshopt_index_buffer(buf: bytes, index_count: int) -> np.ndarray:
    """Decode a zeux/meshoptimizer index buffer (codec 0xE0/0xE1) into a flat index array."""
    if index_count % 3 or (buf[0] & 0xF0) != 0xE0 or (buf[0] & 0x0F) > 1:
        raise ValueError("Not a meshoptimizer index buffer this script can read")
    version = buf[0] & 0x0F
    edge = [[0, 0] for _ in range(16)]
    vfifo = [0] * 16
    eo = vo = nxt = last = 0
    fecmax = 13 if version >= 1 else 15
    code = 1
    data = 1 + index_count // 3
    data_end = len(buf) - 16
    aux = buf[data_end:]
    out = np.empty(index_count, np.int64)

    def index_delta(p, last):
        lead = buf[p]
        p += 1
        v = lead
        if lead >= 128:
            v, sh = lead & 127, 7
            for _ in range(4):
                gb = buf[p]
                p += 1
                v |= (gb & 127) << sh
                sh += 7
                if gb < 128:
                    break
        return (last + ((v >> 1) ^ -(v & 1))) & 0xFFFFFFFF, p

    for i in range(0, index_count, 3):
        if data > data_end:
            raise ValueError("Index buffer ends early")
        ct = buf[code]
        code += 1
        if ct < 0xF0:
            a, b = edge[(eo - 1 - (ct >> 4)) & 15]
            fec = ct & 15
            if fec < fecmax:
                c = nxt if fec == 0 else vfifo[(vo - 1 - fec) & 15]
                f0 = 1 if fec == 0 else 0
                nxt += f0
                vfifo[vo] = c
                vo = (vo + f0) & 15
            else:
                if fec != 15:
                    c = (last + (fec - (fec ^ 3))) & 0xFFFFFFFF
                else:
                    c, data = index_delta(data, last)
                last = c
                vfifo[vo] = c
                vo = (vo + 1) & 15
            out[i : i + 3] = (a, b, c)
            edge[eo] = [c, b]
            eo = (eo + 1) & 15
            edge[eo] = [a, c]
            eo = (eo + 1) & 15
            continue
        if ct < 0xFE:
            ca = aux[ct & 15]
            feb, fec = ca >> 4, ca & 15
            a = nxt
            nxt += 1
            b = nxt if feb == 0 else vfifo[(vo - feb) & 15]
            fb0 = 1 if feb == 0 else 0
            nxt += fb0
            c = nxt if fec == 0 else vfifo[(vo - fec) & 15]
            fc0 = 1 if fec == 0 else 0
            nxt += fc0
            push_b, push_c = fb0, fc0
        else:
            ca = buf[data]
            data += 1
            feb, fec = ca >> 4, ca & 15
            if ca == 0:
                nxt = 0
            if ct == 0xFE:
                a = nxt
                nxt += 1
            else:
                a = 0
            if feb == 0:
                b = nxt
                nxt += 1
            else:
                b = vfifo[(vo - feb) & 15]
            if fec == 0:
                c = nxt
                nxt += 1
            else:
                c = vfifo[(vo - fec) & 15]
            if ct != 0xFE:
                a, data = index_delta(data, last)
                last = a
            if feb == 15:
                b, data = index_delta(data, last)
                last = b
            if fec == 15:
                c, data = index_delta(data, last)
                last = c
            push_b, push_c = int(feb in (0, 15)), int(fec in (0, 15))
        out[i : i + 3] = (a, b, c)
        vfifo[vo] = a
        vo = (vo + 1) & 15
        vfifo[vo] = b
        vo = (vo + push_b) & 15
        vfifo[vo] = c
        vo = (vo + push_c) & 15
        edge[eo] = [b, a]
        eo = (eo + 1) & 15
        edge[eo] = [c, b]
        eo = (eo + 1) & 15
        edge[eo] = [a, c]
        eo = (eo + 1) & 15
    if data != data_end:
        raise ValueError("Index buffer did not decode cleanly")
    return out


def read_buffer(block: bytes, desc: dict) -> bytes | None:
    """Raw bytes of a vertex buffer described by a CTRL entry; None if it is zstd-packed and zstandard is missing."""
    data = block
    if desc["m_bCompressedZSTD"].value:
        data = _zstd_decompress(data)
        if data is None:
            return None
    count, stride = desc["m_nElementCount"].value, desc["m_nElementSizeInBytes"].value
    if desc["m_bMeshoptCompressed"].value:
        return decode_meshopt_v1(data, count, stride)
    return bytes(data[: count * stride])


def read_indices(block: bytes, desc: dict) -> np.ndarray:
    count, size = desc["m_nElementCount"].value, desc["m_nElementSizeInBytes"].value
    data = block
    if desc["m_bCompressedZSTD"].value:
        data = _zstd_decompress(data)
        if data is None:
            raise RuntimeError("The gun index buffer is zstd-packed: run  pip install zstandard")
    if desc["m_bMeshoptCompressed"].value:
        return decode_meshopt_index_buffer(data, count)
    return np.frombuffer(data, np.uint16 if size == 2 else np.uint32, count).astype(np.int64)


def decode_normals(u32: np.ndarray) -> np.ndarray:
    """Normals from Source 2's packed tangent frame (bits 12..31), as the engine reads them."""
    u = u32.astype(np.int64)
    x = ((u >> 12) & 0x3FF) / 1023.0 * 2 - 1
    y = ((u >> 22) & 0x3FF) / 1023.0 * 2 - 1
    z = 1 - np.abs(x) - np.abs(y)
    negz = np.clip(-z, 0, 1)
    x = x + np.where(x >= 0, -negz, negz)
    y = y + np.where(y >= 0, -negz, negz)
    n = np.stack([x, y, z], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def encode_tangent_frame(nrm: np.ndarray, tan: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pack normal, tangent and bitangent sign (Source 2 axes) into the u32 the gun's vertices use."""
    u = pack_oct_normal_into_u32(np.zeros(len(nrm), np.uint32), nrm)
    n = decode_normals(u)
    ts = np.where(n[:, 2] >= 0, 1.0, -1.0)
    rcp = 1.0 / (ts + n[:, 2])
    t0 = np.stack([-ts * n[:, 0] ** 2 * rcp + 1.0, -ts * n[:, 0] * n[:, 1] * rcp, -ts * n[:, 0]], 1)
    b0 = np.cross(n, t0)
    ang = np.mod(np.arctan2((tan * b0).sum(1), (tan * t0).sum(1)), 2 * np.pi)
    tb = np.round(ang / (2 * np.pi) * 2047).astype(np.uint32) % 2047
    sign = (w > 0).astype(np.uint32)
    return u | (tb << np.uint32(1)) | sign


def pack_vertices(pos_s2: np.ndarray, uv: np.ndarray, frame: np.ndarray, bone: int) -> bytes:
    rec = np.zeros(len(pos_s2), dtype=[("p", "<f4", 3), ("uv", "<i2", 2), ("f", "<u4"), ("b", "u1", 4)])
    rec["p"] = pos_s2
    rec["uv"] = np.clip(np.round(uv * 32767), -32767, 32767)
    rec["f"] = frame
    rec["b"] = bone
    assert rec.itemsize == STRIDE
    return rec.tobytes()


# ---- KV3 helpers ----------------------------------------------------------------------------------
def _floats(kv) -> list[float]:
    return [e.value for e in kv.value]


def _set_floats(kv, values) -> None:
    for e, v in zip(kv.value, values):
        e.value = float(v)


def _bones(mdat) -> list:
    return mdat.value["m_skeleton"].value["m_bones"].value


def _bone_index(mdat, name: str) -> int:
    for i, b in enumerate(_bones(mdat)):
        if b.value["m_boneName"].value == name:
            return i
    raise KeyError(f"Bone {name} not in mesh skeleton")


def _inv_bind(mdat, i: int) -> np.ndarray:
    return np.array(_floats(_bones(mdat)[i].value["m_invBindPose"])).reshape(3, 4)


def grow_bone_box(mdat, bone_i: int, pts_s2: np.ndarray) -> None:
    """Bone box (centre and half size, bone space) and sphere radius must cover the new vertices."""
    b = _bones(mdat)[bone_i].value
    m = _inv_bind(mdat, bone_i)
    q = pts_s2 @ m[:, :3].T + m[:, 3]
    c = np.array(_floats(b["m_bbox"].value["m_vecCenter"]))
    h = np.array(_floats(b["m_bbox"].value["m_vecSize"]))
    lo = np.minimum(c - h, q.min(0))
    hi = np.maximum(c + h, q.max(0))
    _set_floats(b["m_bbox"].value["m_vecCenter"], (lo + hi) / 2)
    _set_floats(b["m_bbox"].value["m_vecSize"], (hi - lo) / 2)
    b["m_flSphereRadius"].value = float(max(b["m_flSphereRadius"].value, np.linalg.norm(q, axis=1).max()))


def move_muzzle_attachments(mdat, tip_s2: np.ndarray) -> int:
    moved = 0
    for att in mdat.value["m_attachments"].value:
        a = att.value["value"].value
        if a["m_name"].value not in MUZZLE_ATTACHMENTS:
            continue
        bone = a["m_influenceNames"].value[0].value
        m = _inv_bind(mdat, _bone_index(mdat, bone))
        _set_floats(a["m_vInfluenceOffsets"].value[0], m[:, :3] @ tip_s2 + m[:, 3])
        moved += 1
    return moved


# ---- main work ------------------------------------------------------------------------------------
def build(vanilla_path: str, base_path: str, out_path: str, glb_path: str) -> dict:
    g = pg.load_gun_glb(glb_path)
    _, _, van_blocks = kv3_tool.parse_resource(open(vanilla_path, "rb").read())
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(open(base_path, "rb").read())
    blocks = list(blocks)
    if [t for t, _ in blocks] != [t for t, _ in van_blocks]:
        raise RuntimeError(f"{base_path} does not have the block layout of the vanilla model")

    ctrl_i = next(i for i, (t, _) in enumerate(blocks) if t == "CTRL")
    fmt_guid, _, _, ctrl = kv3_tool.decode_kv3(blocks[ctrl_i][1])
    _, _, _, van_ctrl = kv3_tool.decode_kv3(van_blocks[ctrl_i][1])
    van_meshes = {m.value["m_Name"].value: m.value for m in van_ctrl.value["embedded_meshes"].value}

    tip_s2 = None
    report = {}
    mdat_done = set()
    for mesh_kv in ctrl.value["embedded_meshes"].value:
        mv = mesh_kv.value
        name = mv["m_Name"].value
        if name not in GUN_LODS:
            continue
        lod = GUN_LODS[name]
        van = van_meshes[name]
        vb_d, ib_d = van["m_vertexBuffers"].value[0].value, van["m_indexBuffers"].value[0].value
        vb_i, ib_i = vb_d["m_nBlockIndex"].value, ib_d["m_nBlockIndex"].value
        nv, stride = vb_d["m_nElementCount"].value, vb_d["m_nElementSizeInBytes"].value
        if stride != STRIDE:
            raise RuntimeError(f"{name}: unexpected vertex size {stride}")
        verts = bytearray(read_buffer(van_blocks[vb_i][1], vb_d))
        idx = read_indices(van_blocks[ib_i][1], ib_d)

        data_i = mv["m_nDataBlock"].value
        fg_m, _, _, mdat = kv3_tool.decode_kv3(van_blocks[data_i][1])
        bone = _bone_index(mdat, GUN_BONE)

        if lod == 0:  # the GLB must be this exact model, or the nose would be built in the wrong place
            p_old = np.frombuffer(bytes(verts), np.float32).reshape(nv, 6)[:, :3]
            if len(g["pos"]) != nv or np.abs(pg.glb_to_s2(g["pos"]) - p_old).max() > 1e-2:
                raise RuntimeError(
                    f"{glb_path} does not match the gun in {vanilla_path}. Delete it and run build_all.py again "
                    "so it is exported from the current game files."
                )

        parts = pg.build_parts(g, lod)
        p_s2 = pg.glb_to_s2(parts["pos"])
        n_s2 = pg.glb_to_s2(parts["nrm"], scale=False)
        t_s2 = pg.glb_to_s2(parts["tan"], scale=False)
        frame = encode_tangent_frame(n_s2, t_s2, parts["tan_w"])
        verts += pack_vertices(p_s2, parts["uv"], frame, bone)
        new_idx = np.concatenate([idx, parts["tris"].ravel() + nv])
        total_v = nv + len(p_s2)
        if total_v > 65535 and ib_d["m_nElementSizeInBytes"].value == 2:
            raise RuntimeError(f"{name}: too many vertices for 16-bit indices")
        ib_bytes = new_idx.astype(np.uint16 if ib_d["m_nElementSizeInBytes"].value == 2 else np.uint32).tobytes()

        # buffers: always written uncompressed
        blocks[vb_i] = ("MVTX", bytes(verts))
        blocks[ib_i] = ("MIDX", ib_bytes)
        vb_c, ib_c = mv["m_vertexBuffers"].value[0].value, mv["m_indexBuffers"].value[0].value
        vb_c["m_nElementCount"].value = total_v
        vb_c["m_bMeshoptCompressed"].value = False
        vb_c["m_bCompressedZSTD"].value = False
        ib_c["m_nElementCount"].value = len(new_idx)
        ib_c["m_bMeshoptCompressed"].value = False
        ib_c["m_bCompressedZSTD"].value = False

        # the tools-only second UV set has one entry per vertex too; new vertices get (0, 0)
        for tb_c, tb_v in zip(mv["m_toolsBuffers"].value, van["m_toolsBuffers"].value):
            td, tdv = tb_c.value, tb_v.value
            t_i, t_n, t_s = tdv["m_nBlockIndex"].value, tdv["m_nElementCount"].value, tdv["m_nElementSizeInBytes"].value
            old = read_buffer(van_blocks[t_i][1], tdv)
            if old is None:
                print(f"[WARN] {name}: zstandard is not installed, so the tools-only UV set is written as zeros "
                      "(pip install zstandard keeps it). The game does not use it.")
                old = bytes(t_n * t_s)
            blocks[t_i] = ("MVTX", old + bytes(len(p_s2) * t_s))
            td["m_nElementCount"].value = total_v
            td["m_bMeshoptCompressed"].value = False
            td["m_bCompressedZSTD"].value = False

        # draw call, bounds, bone box
        so = mdat.value["m_sceneObjects"].value[0].value
        dcs = so["m_drawCalls"].value
        if len(dcs) != 1:
            raise RuntimeError(f"{name}: expected one draw call, found {len(dcs)}")
        dc = dcs[0].value
        dc["m_nVertexCount"].value = total_v
        dc["m_nIndexCount"].value = len(new_idx)
        lo = np.minimum(_floats(so["m_vMinBounds"]), p_s2.min(0))
        hi = np.maximum(_floats(so["m_vMaxBounds"]), p_s2.max(0))
        _set_floats(so["m_vMinBounds"], lo)
        _set_floats(so["m_vMaxBounds"], hi)
        grow_bone_box(mdat, bone, p_s2)
        tip_s2 = pg.glb_to_s2(parts["tip"][None])[0]
        move_muzzle_attachments(mdat, tip_s2)
        blocks[data_i] = ("MDAT", kv3_tool.encode_kv3_v5(fg_m, mdat, compress=True))
        mdat_done.add(data_i)
        report[name] = (nv, total_v, len(idx) // 3, len(new_idx) // 3)

    if tip_s2 is None:
        raise RuntimeError("No gun meshes found in the model")
    # the body meshes carry the same attachments; move them too
    for mesh_kv in ctrl.value["embedded_meshes"].value:
        data_i = mesh_kv.value["m_nDataBlock"].value
        if data_i in mdat_done:
            continue
        fg_m, _, _, mdat = kv3_tool.decode_kv3(blocks[data_i][1])
        if move_muzzle_attachments(mdat, tip_s2):
            blocks[data_i] = ("MDAT", kv3_tool.encode_kv3_v5(fg_m, mdat, compress=True))

    blocks[ctrl_i] = ("CTRL", kv3_tool.encode_kv3_v5(fmt_guid, ctrl, compress=True))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(kv3_tool.build_resource(hdr_ver, res_ver, blocks))
    return report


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
        cmd = [s2v, "-i", out_path, "-o", tmp, "--gltf_export_format", "glb", "--gltf_export_materials", *game]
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
    ap.add_argument("--base", default=None, help="model to add the nose to (default: build/ output if present)")
    ap.add_argument("--out", default=OUT_VMDL)
    ap.add_argument("--glb", default=VANILLA_GLB)
    ap.add_argument("--s2v", default=config.S2V_CLI)
    ap.add_argument("--game", default=None, help="Deadlock game/citadel folder (auto-detected if omitted)")
    ap.add_argument("--glb-out", default=OUT_GLB)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    base = args.base or (args.out if os.path.isfile(args.out) else args.vanilla)
    print("Gun from:", args.vanilla)
    print("Rest of the model from:", base)
    report = build(args.vanilla, base, args.out, args.glb)
    for name, (v0, v1, t0, t1) in report.items():
        print(f"  {name}: vertices {v0} -> {v1}, triangles {t0} -> {t1}")
    print("Wrote:", args.out)
    if not args.no_verify:
        game = args.game or config.find_deadlock_citadel_dir(required=False)
        verify(args.out, args.s2v, game, args.glb_out)


if __name__ == "__main__":
    main()
