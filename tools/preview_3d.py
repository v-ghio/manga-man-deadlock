"""Fast software 3D renderer for GLB models with custom texture overrides (no GPU/OpenGL needed)."""

import json
import os
import struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_glb(glb_path: str):
    """Load GLB primitives grouped by material name with positions, normals, UVs, and indices."""
    with open(glb_path, "rb") as f:
        f.read(12)
        jlen, _ = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(jlen).decode("utf-8"))
        blen, _ = struct.unpack("<II", f.read(8))
        bin_data = f.read(blen)

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        cnt = acc["count"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        dt_map = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        dtype = dt_map[acc["componentType"]]
        stride = bv.get("byteStride", 0)
        elem_bytes = np.dtype(dtype).itemsize * ncomp
        if stride == 0 or stride == elem_bytes:
            arr = np.frombuffer(bin_data, dtype=dtype, count=cnt * ncomp, offset=off).reshape(cnt, ncomp)
        else:
            arr = np.empty((cnt, ncomp), dtype=dtype)
            for i in range(cnt):
                arr[i] = np.frombuffer(bin_data, dtype=dtype, count=ncomp, offset=off + i * stride)
        return arr.astype(np.float32) if dtype == np.float32 else arr

    mats = gltf.get("materials", [])
    prims = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mname = mats[prim["material"]].get("name", "mat") if "material" in prim else "mat"
            attrs = prim["attributes"]
            pos = read_acc(attrs["POSITION"])
            nrm = read_acc(attrs["NORMAL"]) if "NORMAL" in attrs else np.zeros_like(pos)
            uv = read_acc(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else np.zeros((len(pos), 2), dtype=np.float32)
            inds = read_acc(prim["indices"]).reshape(-1, 3).astype(np.int32)
            prims.append((mname, pos, nrm, uv, inds))
    return prims


def render_view(prims, textures: dict[str, np.ndarray], yaw_deg: float, pitch_deg: float, width: int, height: int,
                target=None, scale_mul: float = 1.0) -> Image.Image:
    """Render mesh primitives using vectorized scanline triangle rasterization."""
    # Compute global bounds
    all_pos = np.concatenate([p[1] for p in prims], axis=0)
    bmin = all_pos.min(axis=0)
    bmax = all_pos.max(axis=0)
    center = (bmin + bmax) * 0.5 if target is None else np.array(target, dtype=np.float32)
    extent = float(np.linalg.norm(bmax - bmin))

    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    # glTF Y-up: rotate around Y (yaw) then X (pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    R = Rx @ Ry

    cam_scale = (min(width, height) * 0.85 / max(extent, 1e-4)) * scale_mul
    zbuf = np.full((height, width), -1e9, dtype=np.float32)
    cbuf = np.full((height, width, 3), 26, dtype=np.float32)
    # Subtle studio gradient background
    grad = np.linspace(38, 18, height, dtype=np.float32)[:, None, None]
    cbuf[:] = grad

    light_dir = np.array([0.45, 0.65, 0.61], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    fill_dir = np.array([-0.55, 0.25, 0.5], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    for mname, pos, nrm, uv, inds in prims:
        tex = None
        for k, t in textures.items():
            if k in mname.lower():
                tex = t
                break
        if tex is None:
            tex = np.full((4, 4, 3), 180, dtype=np.float32)
        th, tw = tex.shape[:2]

        p_rot = (pos - center) @ R.T
        n_rot = nrm @ R.T

        sx = p_rot[:, 0] * cam_scale + width * 0.5
        sy_2d = -p_rot[:, 1] * cam_scale + height * 0.5
        sz = p_rot[:, 2]

        # Backface cull in screen space
        v0 = inds[:, 0]
        v1 = inds[:, 1]
        v2 = inds[:, 2]
        area = (sx[v1] - sx[v0]) * (sy_2d[v2] - sy_2d[v0]) - (sy_2d[v1] - sy_2d[v0]) * (sx[v2] - sx[v0])
        keep = area < -0.05  # CCW front faces in screen Y-down
        tris = inds[keep]

        # Bounding boxes
        x0 = np.clip(np.floor(np.minimum(np.minimum(sx[tris[:, 0]], sx[tris[:, 1]]), sx[tris[:, 2]])).astype(np.int32), 0, width - 1)
        x1 = np.clip(np.ceil(np.maximum(np.maximum(sx[tris[:, 0]], sx[tris[:, 1]]), sx[tris[:, 2]])).astype(np.int32), 0, width - 1)
        y0 = np.clip(np.floor(np.minimum(np.minimum(sy_2d[tris[:, 0]], sy_2d[tris[:, 1]]), sy_2d[tris[:, 2]])).astype(np.int32), 0, height - 1)
        y1 = np.clip(np.ceil(np.maximum(np.maximum(sy_2d[tris[:, 0]], sy_2d[tris[:, 1]]), sy_2d[tris[:, 2]])).astype(np.int32), 0, height - 1)

        # Skip triangles completely offscreen
        valid = (x1 >= x0) & (y1 >= y0)
        tris = tris[valid]
        x0, x1, y0, y1 = x0[valid], x1[valid], y0[valid], y1[valid]

        for i in range(len(tris)):
            a, b, c = tris[i]
            bx0, bx1, by0, by1 = x0[i], x1[i], y0[i], y1[i]
            ax, ay = sx[a], sy_2d[a]
            bx, by = sx[b], sy_2d[b]
            cx, cy_p = sx[c], sy_2d[c]
            denom = (by - cy_p) * (ax - cx) + (cx - bx) * (ay - cy_p)
            if abs(denom) < 1e-6:
                continue
            inv_d = 1.0 / denom

            px = np.arange(bx0, bx1 + 1, dtype=np.float32)[None, :] + 0.5
            py = np.arange(by0, by1 + 1, dtype=np.float32)[:, None] + 0.5
            w0 = ((by - cy_p) * (px - cx) + (cx - bx) * (py - cy_p)) * inv_d
            w1 = ((cy_p - ay) * (px - cx) + (ax - cx) * (py - cy_p)) * inv_d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            zz = w0 * sz[a] + w1 * sz[b] + w2 * sz[c]
            sub_z = zbuf[by0 : by1 + 1, bx0 : bx1 + 1]
            vis = inside & (zz > sub_z)
            if not np.any(vis):
                continue

            sub_z[vis] = zz[vis]
            uu = np.mod(w0[vis] * uv[a, 0] + w1[vis] * uv[b, 0] + w2[vis] * uv[c, 0], 1.0)
            vv = np.mod(w0[vis] * uv[a, 1] + w1[vis] * uv[b, 1] + w2[vis] * uv[c, 1], 1.0)
            tx = np.clip((uu * (tw - 1)).astype(np.int32), 0, tw - 1)
            ty = np.clip((vv * (th - 1)).astype(np.int32), 0, th - 1)
            col = tex[ty, tx]

            nx = w0[vis] * n_rot[a, 0] + w1[vis] * n_rot[b, 0] + w2[vis] * n_rot[c, 0]
            ny = w0[vis] * n_rot[a, 1] + w1[vis] * n_rot[b, 1] + w2[vis] * n_rot[c, 1]
            nz = w0[vis] * n_rot[a, 2] + w1[vis] * n_rot[b, 2] + w2[vis] * n_rot[c, 2]
            nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
            ndotl = np.clip((nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]) / nlen, 0.0, 1.0)
            fdotl = np.clip((nx * fill_dir[0] + ny * fill_dir[1] + nz * fill_dir[2]) / nlen, 0.0, 1.0)
            lit = 0.42 + 0.55 * ndotl + 0.18 * fdotl

            sub_c = cbuf[by0 : by1 + 1, bx0 : bx1 + 1]
            sub_c[vis] = np.clip(col * lit[:, None], 0, 255)

    return Image.fromarray(cbuf.astype(np.uint8), mode="RGB")


def render_kelvin_sheet(textures: dict[str, np.ndarray], out_path: str, extra_prims=None, drop_materials=()) -> None:
    """Render a 4-panel preview (Face Close-up, Front, 3/4, Back) of Kelvin (extra_prims: more pieces, e.g. the
    Pinocchio nose, as (material, pos, nrm, uv, triangles) in the bind pose; drop_materials: vanilla pieces to leave
    out, e.g. the old backpack when the mango replaces it)."""
    import config
    glb = os.path.join(config.UV_DIR, "kelvin_mats.glb")
    prims = load_glb(glb)
    sculpted = os.path.join(config.UV_DIR, "kelvin_biris_v2.glb")
    if os.path.exists(sculpted):
        sp = load_glb(sculpted)
        if len(sp) >= 5:
            names = ["kelvin_explorer_head", "kelvin_explorer_eye", "kelvin_explorer_upper", "kelvin_explorer_backpack", "kelvin_explorer_lower"]
            gun_prims = [p for p in prims if "gun" in p[0].lower()]
            prims = [(names[i], *sp[i][1:]) for i in range(5)] + gun_prims
    if drop_materials:
        prims = [p for p in prims if not any(m in p[0].lower() for m in drop_materials)]
    if extra_prims:
        prims = prims + list(extra_prims)
    all_pos = np.concatenate([p[1] for p in prims], axis=0)
    bmin, bmax = all_pos.min(axis=0), all_pos.max(axis=0)
    print("Kelvin bounds:", bmin.tolist(), bmax.tolist())
    # Head target is near top 82% of height
    head_y = float(bmin[1] + (bmax[1] - bmin[1]) * 0.84)
    mid_x = float((bmin[0] + bmax[0]) * 0.5)
    mid_z = float((bmin[2] + bmax[2]) * 0.5)

    p1 = render_view(prims, textures, 0, -5, 512, 512, target=[mid_x, head_y, mid_z], scale_mul=3.6)
    p2 = render_view(prims, textures, 0, -6, 512, 512, scale_mul=1.05)
    p3 = render_view(prims, textures, 38, -8, 512, 512, scale_mul=1.05)
    p4 = render_view(prims, textures, 180, -8, 512, 512, scale_mul=1.05)

    sheet = Image.new("RGB", (1024, 1024))
    sheet.paste(p1, (0, 0))
    sheet.paste(p2, (512, 0))
    sheet.paste(p3, (0, 512))
    sheet.paste(p4, (512, 512))
    dr = ImageDraw.Draw(sheet)
    for lbl, xy in [("FACE CLOSE-UP", (12, 12)), ("FRONT", (524, 12)), ("3/4 VIEW", (12, 524)), ("BACK", (524, 524))]:
        dr.rectangle([xy[0] - 4, xy[1] - 2, xy[0] + 120, xy[1] + 18], fill=(0, 0, 0))
        dr.text(xy, lbl, fill=(255, 220, 120))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    print("Saved 3D preview:", out_path)


if __name__ == "__main__":
    import config
    uv_dir = config.UV_DIR
    dec_dir = config.DEC_DIR
    texs = {
        "kelvin_explorer_head": np.asarray(Image.open(os.path.join(uv_dir, "head_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_eye": np.asarray(Image.open(os.path.join(dec_dir, r"models/heroes_staging/kelvin/materials/kelvin_1004_color_png_8e0b48e5.png")).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_upper": np.asarray(Image.open(os.path.join(uv_dir, "upper_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_lower": np.asarray(Image.open(os.path.join(uv_dir, "lower_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_backpack": np.asarray(Image.open(os.path.join(uv_dir, "backpack_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_gun": np.asarray(Image.open(os.path.join(uv_dir, "gun_color_rgb.png")).convert("RGB"), dtype=np.float32),
    }
    render_kelvin_sheet(texs, os.path.join(config.PREV_DIR, "kelvin_orig_3d.png"))
