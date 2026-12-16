"""Render UV wireframes from kelvin.glb and kelvin_fx_bomb_model.glb onto their decompiled PNG textures."""

import json
import os
import struct
import sys
from PIL import Image, ImageDraw
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

BASE_DIR = config.BASE_DIR
DEC_DIR = config.DEC_DIR
UV_DIR = config.UV_DIR
os.makedirs(UV_DIR, exist_ok=True)


def extract_glb_uvs_by_material(glb_path: str) -> dict[str, list]:
    """Read glTF primitive UVs grouped by material name directly from GLB."""
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<III", f.read(12))
        jlen, jtype = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(jlen).decode("utf-8"))
        blen, btype = struct.unpack("<II", f.read(8))
        bin_data = f.read(blen)

    def read_accessor(idx: int):
        acc = gltf["accessors"][idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        atype = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        fmt_char = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}[ctype]
        csize = struct.calcsize(fmt_char)
        stride = bv.get("byteStride", ncomp * csize)
        out = []
        for i in range(count):
            pos = offset + i * stride
            vals = struct.unpack_from("<" + fmt_char * ncomp, bin_data, pos)
            out.append(vals[0] if ncomp == 1 else vals)
        return out

    materials = gltf.get("materials", [])
    by_mat: dict[str, list] = {}
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            mat_idx = prim.get("material", 0)
            mat_name = materials[mat_idx].get("name", f"mat_{mat_idx}") if mat_idx < len(materials) else f"mat_{mat_idx}"
            attrs = prim.get("attributes", {})
            if "TEXCOORD_0" not in attrs or "indices" not in prim:
                continue
            uvs = read_accessor(attrs["TEXCOORD_0"])
            indices = read_accessor(prim["indices"])
            tris = []
            for i in range(0, len(indices), 3):
                tris.append((uvs[indices[i]], uvs[indices[i + 1]], uvs[indices[i + 2]]))
            by_mat.setdefault(mat_name, []).extend(tris)
    return by_mat


def draw_uv_overlay(tex_path: str, tris: list, out_path: str) -> None:
    if os.path.exists(tex_path):
        im = Image.open(tex_path).convert("RGBA")
        # Dim background slightly so UV lines pop
        bg = Image.new("RGBA", im.size, (0, 0, 0, 90))
        im = Image.alpha_composite(im, bg)
    else:
        im = Image.new("RGBA", (2048, 2048), (20, 20, 20, 255))

    w, h = im.size
    draw = ImageDraw.Draw(im)
    for (u0, v0), (u1, v1), (u2, v2) in tris:
        pts = [(u0 * w, v0 * h), (u1 * w, v1 * h), (u2 * w, v2 * h)]
        draw.polygon(pts, outline=(0, 255, 220, 180))
    im.save(out_path)
    print(f"Saved UV overlay ({len(tris)} tris): {out_path}")


def main() -> None:
    kelvin_glb = os.path.join(DEC_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.glb")
    by_mat = extract_glb_uvs_by_material(kelvin_glb)
    print("Kelvin GLB materials:", {k: len(v) for k, v in by_mat.items()})

    mat_tex_map = {
        "kelvin_explorer_head": os.path.join(DEC_DIR, "models/heroes_staging/kelvin/materials/kelvin_1001_color_png_1af20abd.png"),
        "kelvin_explorer_eye": os.path.join(DEC_DIR, "models/heroes_staging/kelvin/materials/kelvin_1004_color_png_8e0b48e5.png"),
        "kelvin_explorer_upper": os.path.join(DEC_DIR, "models/heroes_staging/kelvin_explorer/materials/kelvin_shape_upper_color_png_b45117d9.png"),
        "kelvin_explorer_lower": os.path.join(DEC_DIR, "models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_color_png_10a75f59.png"),
        "kelvin_explorer_backpack": os.path.join(DEC_DIR, "models/heroes_staging/kelvin_explorer/materials/kelvin_shape_backpack_color_png_f81eab2e.png"),
        "kelvin_gun": os.path.join(DEC_DIR, "models/heroes_staging/kelvin/materials/kelvin_gun_color_png_1e492957.png"),
    }

    for mat_name, tris in by_mat.items():
        matched_tex = ""
        for key, path in mat_tex_map.items():
            if key in mat_name.lower():
                matched_tex = path
                break
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in mat_name)
        draw_uv_overlay(matched_tex, tris, os.path.join(UV_DIR, f"uv_{safe}.png"))

    bomb_glb = os.path.join(DEC_DIR, "models", "abilities", "kelvin_fx_bomb_model.glb")
    if os.path.exists(bomb_glb):
        b_mats = extract_glb_uvs_by_material(bomb_glb)
        print("Bomb GLB materials:", {k: len(v) for k, v in b_mats.items()})
        for mat_name, tris in b_mats.items():
            tex = os.path.join(DEC_DIR, "models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_color_png_10a75f59.png")
            draw_uv_overlay(tex, tris, os.path.join(UV_DIR, "uv_bomb_model.png"))


if __name__ == "__main__":
    main()
