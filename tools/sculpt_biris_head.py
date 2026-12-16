"""Sculpt Kelvin's 3D head mesh (kelvin_v2/kelvin.vmdl_c, all 3 LODs) to match Biris's jawline, goatee, and hair."""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kv3_tool

BASE_DIR = r"e:\Scripts e Ferramentas\Manga-man"
PAK_DIR = r"H:\SteamLibrary\steamapps\common\Deadlock\game\citadel\pak01_dir.vpk"
GAME_DIR = r"H:\SteamLibrary\steamapps\common\Deadlock\game\citadel"
S2V_CLI = os.path.join(BASE_DIR, "tools", "Source2Viewer-CLI.exe")
RAW_VMDL = os.path.join(BASE_DIR, "extracted", "raw", "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
BUILD_VMDL = os.path.join(BASE_DIR, "build", "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
OUT_GLB = os.path.join(BASE_DIR, "work", "uvs", "kelvin_biris_sculpted.glb")

BITS_V0 = (0, 2, 4, 8)
BITS_V1 = (0, 1, 2, 4, 8)
REV8 = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))


def _unzigzag8(v: int) -> int:
    return (-(v & 1) ^ (v >> 1)) & 0xFF


def _unzigzag16(v: int) -> int:
    return (-(v & 1) ^ (v >> 1)) & 0xFFFF


def _rotl32(v: int, r: int) -> int:
    return ((v << r) | (v >> (32 - r))) & 0xFFFFFFFF if r else v


def _decode_bytes_group(data: bytes, pos: int, bits: int) -> tuple[int, bytearray]:
    if bits == 0:
        return pos, bytearray(16)
    if bits == 8:
        return pos + 16, bytearray(data[pos : pos + 16])
    out = bytearray(16)
    if bits == 1:
        dv = pos + 2
        oi = 0
        for b in (REV8[data[pos]], REV8[data[pos + 1]]):
            for _ in range(8):
                enc = (b >> 7) & 1
                b = (b << 1) & 0xFF
                if enc == 1:
                    out[oi] = data[dv]
                    dv += 1
                else:
                    out[oi] = 0
                oi += 1
        return dv, out
    if bits == 2:
        dv = pos + 4
        oi = 0
        for p in range(pos, pos + 4):
            b = data[p]
            for _ in range(4):
                enc = (b >> 6) & 3
                b = (b << 2) & 0xFF
                if enc == 3:
                    out[oi] = data[dv]
                    dv += 1
                else:
                    out[oi] = enc
                oi += 1
        return dv, out
    if bits == 4:
        dv = pos + 8
        oi = 0
        for p in range(pos, pos + 8):
            b = data[p]
            for _ in range(2):
                enc = (b >> 4) & 15
                b = (b << 4) & 0xFF
                if enc == 15:
                    out[oi] = data[dv]
                    dv += 1
                else:
                    out[oi] = enc
                oi += 1
        return dv, out
    raise ValueError(f"Unsupported meshopt bit width: {bits}")


def meshopt_decode_vertex_buffer(data: bytes, vertex_count: int, vertex_size: int) -> bytearray:
    """Decode a meshoptimizer v0/v1 compressed vertex buffer block into raw uncompressed bytes."""
    header = data[0]
    if (header & 0xF0) != 0xA0:
        raise ValueError(f"Invalid meshopt vertex header byte: {hex(header)}")
    ver = header & 0x0F
    tail_size = vertex_size + (0 if ver == 0 else vertex_size // 4)
    tail_min = 32 if ver == 0 else 24
    tail_pad = max(tail_size, tail_min)
    tail = data[len(data) - tail_size :]
    last = bytearray(tail[:vertex_size])
    channels = None if ver == 0 else tail[vertex_size:]
    vb_size = min((8192 // vertex_size) & ~15, 256)

    pos = 1
    out = bytearray(vertex_count * vertex_size)
    voff = 0
    while voff < vertex_count:
        cnt = min(vb_size, vertex_count - voff)
        cnt_al = (cnt + 15) & ~15
        ctrl_sz = 0 if ver == 0 else vertex_size // 4
        ctrl = data[pos : pos + ctrl_sz]
        pos += ctrl_sz
        for k in range(0, vertex_size, 4):
            cb = 0 if ver == 0 else ctrl[k // 4]
            buf = [None] * 4
            for j in range(4):
                c = (cb >> (j * 2)) & 3
                if c == 3:
                    buf[j] = data[pos : pos + cnt]
                    pos += cnt
                elif c == 2:
                    buf[j] = bytes(cnt)
                else:
                    bits_tbl = BITS_V0 if ver == 0 else BITS_V1[c:]
                    hsz = (cnt_al // 16 + 3) // 4
                    hdr = data[pos : pos + hsz]
                    pos += hsz
                    b_out = bytearray()
                    for g in range(cnt_al // 16):
                        bk = (hdr[g // 4] >> ((g % 4) * 2)) & 3
                        pos, grp = _decode_bytes_group(data, pos, bits_tbl[bk])
                        b_out.extend(grp)
                    buf[j] = bytes(b_out[:cnt])
            ch = 0 if ver == 0 else channels[k // 4]
            mode = ch & 3
            if mode == 0:
                for j in range(4):
                    p = last[k + j]
                    bj = buf[j]
                    base = voff * vertex_size + k + j
                    for i in range(cnt):
                        p = (_unzigzag8(bj[i]) + p) & 0xFF
                        out[base + i * vertex_size] = p
            elif mode == 1:
                for j in (0, 2):
                    p = last[k + j] | (last[k + j + 1] << 8)
                    b0, b1 = buf[j], buf[j + 1]
                    base = voff * vertex_size + k + j
                    for i in range(cnt):
                        v = b0[i] | (b1[i] << 8)
                        p = (_unzigzag16(v) + p) & 0xFFFF
                        o = base + i * vertex_size
                        out[o] = p & 0xFF
                        out[o + 1] = p >> 8
            elif mode == 2:
                rot = (32 - (ch >> 4)) & 31
                p = struct.unpack_from("<I", last, k)[0]
                b0, b1, b2, b3 = buf
                base = voff * vertex_size + k
                for i in range(cnt):
                    v = b0[i] | (b1[i] << 8) | (b2[i] << 16) | (b3[i] << 24)
                    p = _rotl32(v, rot) ^ p
                    struct.pack_into("<I", out, base + i * vertex_size, p)
            else:
                raise ValueError(f"Invalid channel mode: {mode}")
        last[:] = out[(voff + cnt - 1) * vertex_size : (voff + cnt) * vertex_size]
        voff += cnt

    if len(data) - pos != tail_pad:
        raise RuntimeError(f"meshopt trailing byte mismatch: left={len(data) - pos} expected={tail_pad}")
    return out


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sculpt_head_vertices(pos: np.ndarray, head_cnt: int) -> np.ndarray:
    """Smoothly trim beard protrusion, narrow jawline, soften pompadour, and relax angry brow on [:head_cnt]."""
    hp = pos[:head_cnt].copy()
    x = hp[:, 0]  # Forward (+X inches)
    y = hp[:, 1]  # Left/Right (inches)
    z = hp[:, 2]  # Up (+Z inches)

    # 1. Trim giant shovel beard below mouth (z < 85.2, x > 0.5) toward Biris's neat goatee & jawline
    w_beard = _smoothstep(85.2, 83.4, z) * _smoothstep(0.5, 2.2, x)
    fwd_target = 4.55 - 0.60 * np.maximum(0.0, (84.2 - z) / 4.0)
    x = x - w_beard * 0.88 * np.maximum(0.0, x - fwd_target)

    # Slim wide flaring side-beard cheeks & mutton-chops inward into a defined human jawline
    w_side = _smoothstep(87.2, 84.5, z) * _smoothstep(-0.2, 1.8, x) * _smoothstep(1.75, 3.2, np.abs(y))
    y = y * (1.0 - 0.48 * w_side)

    # Lift hanging lower beard tip upward into a clean chin goatee
    w_lift = _smoothstep(83.6, 79.4, z) * _smoothstep(1.0, 2.8, x)
    z = z + 1.75 * w_lift

    # 2. Soften towering rigid pompadour into Biris's softer wavy hair
    w_hair_top = _smoothstep(91.0, 92.5, z)
    z = z - w_hair_top * 0.34 * np.maximum(0.0, z - 91.2)
    w_pomp = _smoothstep(91.0, 94.0, z) * _smoothstep(2.4, 4.4, x)
    x = x - 0.85 * w_pomp

    # 3. Gently lift inner angry brow ridge for a friendly Biris expression
    w_brow = np.exp(-((np.abs(y) - 0.55) / 0.70) ** 2 - ((z - 89.55) / 0.65) ** 2) * _smoothstep(3.0, 4.2, x)
    z = z + 0.24 * w_brow

    out = pos.copy()
    out[:head_cnt, 0] = x
    out[:head_cnt, 1] = y
    out[:head_cnt, 2] = z
    return out


def ensure_raw_vmdl() -> None:
    if os.path.exists(RAW_VMDL):
        return
    os.makedirs(os.path.dirname(RAW_VMDL), exist_ok=True)
    subprocess.run(
        [
            S2V_CLI,
            "-i", PAK_DIR,
            "-f", "models/heroes_staging/kelvin_v2/kelvin.vmdl_c",
            "-o", os.path.join(BASE_DIR, "extracted", "raw"),
        ],
        check=True,
    )


def main() -> None:
    ensure_raw_vmdl()
    raw_bytes = open(RAW_VMDL, "rb").read()
    hv, rv, blocks = kv3_tool.parse_resource(raw_bytes)

    ctrl_idx = next(i for i, (t, _) in enumerate(blocks) if t == "CTRL")
    fg_ctrl, _, _, ctrl_root = kv3_tool.decode_kv3(blocks[ctrl_idx][1])
    emb_meshes = ctrl_root.value["embedded_meshes"].value

    # Find all body LOD embedded meshes and their kelvin_explorer_head vertex ranges
    body_jobs = []
    for em in emb_meshes:
        mname = em.value["m_Name"].value
        if not mname.startswith("body"):
            continue
        mdat_idx = em.value["m_nDataBlock"].value
        vb = em.value["m_vertexBuffers"].value[0]
        vb_block = vb.value["m_nBlockIndex"].value
        vcount = vb.value["m_nElementCount"].value
        vsize = vb.value["m_nElementSizeInBytes"].value

        _, _, _, mdat_root = kv3_tool.decode_kv3(blocks[mdat_idx][1])
        dcs = mdat_root.value["m_sceneObjects"].value[0].value["m_drawCalls"].value
        head_dc = next(dc for dc in dcs if "kelvin_explorer_head" in dc.value["m_material"].value)
        head_sv = head_dc.value.get("m_nStartVertex", kv3_tool.KVValue("int", 0)).value
        head_vc = head_dc.value["m_nVertexCount"].value
        if head_sv != 0:
            raise RuntimeError(f"Expected head startVertex=0 for {mname}, got {head_sv}")
        body_jobs.append((mname, vb, vb_block, vcount, vsize, head_vc))

    new_blocks = list(blocks)
    dtype_28 = np.dtype([("pos", "<3f4"), ("rest", "V16")])

    for mname, vb_kv, vb_block, vcount, vsize, head_vc in body_jobs:
        assert vsize == 28, f"Unexpected stride {vsize} for {mname}"
        raw_vb = meshopt_decode_vertex_buffer(blocks[vb_block][1], vcount, vsize)
        arr = np.frombuffer(raw_vb, dtype=dtype_28).copy()
        before_min = arr["pos"][:head_vc].min(axis=0).round(2)
        before_max = arr["pos"][:head_vc].max(axis=0).round(2)
        arr["pos"] = sculpt_head_vertices(arr["pos"], head_vc)
        after_min = arr["pos"][:head_vc].min(axis=0).round(2)
        after_max = arr["pos"][:head_vc].max(axis=0).round(2)
        print(f"Sculpted {mname:10s} (head={head_vc}/{vcount}): before {before_min}..{before_max} -> after {after_min}..{after_max}")

        new_blocks[vb_block] = ("MVTX", arr.tobytes())
        vb_kv.value["m_bMeshoptCompressed"] = kv3_tool.KVValue("bool", False, vb_kv.value["m_bMeshoptCompressed"].flag)

    new_blocks[ctrl_idx] = ("CTRL", kv3_tool.encode_kv3_v5(fg_ctrl, ctrl_root, compress=True))
    os.makedirs(os.path.dirname(BUILD_VMDL), exist_ok=True)
    with open(BUILD_VMDL, "wb") as f:
        f.write(kv3_tool.build_resource(hv, rv, new_blocks))
    print("Wrote sculpted model:", BUILD_VMDL)

    # Verify with Source2Viewer-CLI loader + export GLB for 3D UV projection & previews
    res = subprocess.run(
        [S2V_CLI, "-i", BUILD_VMDL, "--test", "--test_loader", "--test_gltf", "--game", GAME_DIR],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Sculpted VMDL validation failed:\n{res.stdout}\n{res.stderr}")
    print("Source2Viewer --test --test_loader --test_gltf PASSED!")

    with tempfile.TemporaryDirectory() as tmp:
        exp = subprocess.run(
            [S2V_CLI, "-i", BUILD_VMDL, "-o", tmp, "--gltf_export_format", "glb", "--gltf_mesh_list", "body", "--game", GAME_DIR],
            capture_output=True,
            text=True,
        )
        if exp.returncode != 0:
            raise RuntimeError(f"GLB export failed:\n{exp.stdout}\n{exp.stderr}")
        glb_found = None
        for root_d, _, fns in os.walk(tmp):
            for fn in fns:
                if fn.lower().endswith(".glb"):
                    glb_found = os.path.join(root_d, fn)
                    break
        if not glb_found:
            raise FileNotFoundError("No .glb exported from sculpted kelvin.vmdl_c")
        os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
        shutil.copy2(glb_found, OUT_GLB)
        print("Exported sculpted GLB:", OUT_GLB)


if __name__ == "__main__":
    main()
