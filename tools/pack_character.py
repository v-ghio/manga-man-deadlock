"""Pack all Biris / Homem Manga character & weapon textures and materials into build/."""

import glob
import os
import sys
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtex_packer
import kv3_tool
import config

BASE_DIR = config.BASE_DIR
RAW_DIR = config.RAW_DIR
TEX_DIR = config.TEX_DIR
BUILD_DIR = config.BUILD_DIR


def main() -> None:
    tex_jobs = [
        (
            r"models/heroes_staging/kelvin/materials/kelvin_1001_color_png_1af20abd.vtex_c",
            os.path.join(TEX_DIR, "kelvin_1001_color_biris.png"),
            True,
        ),
        (
            r"models/heroes_staging/kelvin/materials/kelvin_1001_normal_png_f6195359.vtex_c",
            os.path.join(TEX_DIR, "kelvin_1001_normal_biris.png"),
            False,
        ),
        (
            r"models/heroes_staging/kelvin/materials/kelvin_1001_ao_png_12fd5980.vtex_c",
            os.path.join(TEX_DIR, "kelvin_1001_ao_biris.png"),
            False,
        ),
        (
            r"models/heroes_staging/kelvin/materials/kelvin_1004_color_png_8e0b48e5.vtex_c",
            os.path.join(TEX_DIR, "kelvin_1004_color_hazel.png"),
            True,
        ),
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_upper_color_png_b45117d9.vtex_c",
            os.path.join(TEX_DIR, "kelvin_shape_upper_color.png"),
            True,
        ),
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_color_png_10a75f59.vtex_c",
            os.path.join(TEX_DIR, "kelvin_shape_lower_color.png"),
            True,
        ),
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_backpack_color_png_f81eab2e.vtex_c",
            os.path.join(TEX_DIR, "kelvin_shape_backpack_color.png"),
            True,
        ),
        (
            r"models/heroes_staging/kelvin/materials/kelvin_gun_color_png_1e492957.vtex_c",
            os.path.join(TEX_DIR, "kelvin_gun_color.png"),
            True,
        ),
        # Pinocchio gun: plain AO and flat normals under the nose, twig, leaf and mango patches
        (
            r"models/heroes_staging/kelvin/materials/kelvin_gun_ao_png_1b0469d7.vtex_c",
            os.path.join(TEX_DIR, "kelvin_gun_ao.png"),
            False,
        ),
        (
            r"models/heroes_staging/kelvin/materials/kelvin_gun_normal_png_52ed88d2.vtex_c",
            os.path.join(TEX_DIR, "kelvin_gun_normal.png"),
            False,
        ),
    ]
    for rel, src_png, is_srgb in tex_jobs:
        if not os.path.isfile(src_png):
            print("[INFO] Skipping missing optional texture (run model_biris_face_v2.py with work/refs/ to generate):", os.path.basename(src_png))
            continue
        tpl = os.path.join(RAW_DIR, rel.replace("/", os.sep))
        out = os.path.join(BUILD_DIR, rel.replace("/", os.sep))
        vtex_packer.pack_vtex_file(tpl, src_png, out, srgb=is_srgb)
        print("Packed:", rel)

    # Giant mango backpack: plain normal, AO and glow maps for the backpack material, so the mango does not show
    # the old log's bumps, baked shadows or the pulsing glow of the old tank. The game files are found by name in
    # extracted/raw (extract_kelvin.py takes the whole kelvin_explorer folder).
    mat_dir = os.path.join(RAW_DIR, "models", "heroes_staging", "kelvin_explorer", "materials")
    for pattern, png in (
        ("kelvin_shape_backpack_normal_png_*.vtex_c", "kelvin_shape_backpack_normal.png"),
        ("kelvin_shape_backpack_ao_png_*.vtex_c", "kelvin_shape_backpack_ao.png"),
        ("kelvin_shape_backpack_emmisive_mask_png_*.vtex_c", "kelvin_shape_backpack_selfillum.png"),
    ):
        src_png = os.path.join(TEX_DIR, png)
        found = sorted(glob.glob(os.path.join(mat_dir, pattern)))
        if not os.path.isfile(src_png) or len(found) != 1:
            print(f"[WARN] Not packed: {png} (game file {pattern}: {len(found)} found). The mango may show the old "
                  "backpack's bumps or shadows.")
            continue
        rel = os.path.relpath(found[0], RAW_DIR)
        try:
            vtex_packer.pack_vtex_file(found[0], src_png, os.path.join(BUILD_DIR, rel), srgb=False)
        except NotImplementedError as e:
            print(f"[WARN] Not packed: {png} ({e}). The mango may show the old backpack's bumps or shadows.")
            continue
        print("Packed:", rel.replace(os.sep, "/"))

    # Pack 4x4 NPR transmissive tint textures (warm skin/mango-orange instead of olive/frostbite blue)
    npr_jobs = [
        (r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_head_vmat_g_tnprtransmissivecolor_d824a8d7.vtex_c", (212, 138, 102, 255)),
        (r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_upper_vmat_g_tnprtransmissivecolor_ad5898d4.vtex_c", (215, 112, 34, 255)),
        (r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_lower_vmat_g_tnprtransmissivecolor_ad5898d4.vtex_c", (190, 118, 38, 255)),
        (r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_backpack_vmat_g_tnprtransmissivecolor_ad5898d4.vtex_c", (245, 118, 22, 255)),
    ]
    for rel, rgba in npr_jobs:
        tpl = os.path.join(RAW_DIR, rel.replace("/", os.sep))
        out = os.path.join(BUILD_DIR, rel.replace("/", os.sep))
        img = Image.new("RGBA", (4, 4), rgba)
        vtex_packer.pack_vtex_file(tpl, img, out, srgb=True)
        print("Packed NPR tint:", rel)

    # Edit character VMATs (warm outline, warm subsurface; the rotten mango backpack does not glow)
    vmat_jobs = [
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_head.vmat_c",
            {
                "g_vSolidOutlineTint1": [0.18, 0.09, 0.05, 0.0],
                "TextureNprTramsissiveColor1": [0.35, 0.20, 0.14, 0.0],
            },
        ),
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_upper.vmat_c",
            {
                "g_vSolidOutlineTint1": [0.10, 0.18, 0.06, 0.0],
                "TextureNprTramsissiveColor1": [0.26, 0.16, 0.06, 0.0],
            },
        ),
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_lower.vmat_c",
            {
                "g_vSolidOutlineTint1": [0.10, 0.18, 0.06, 0.0],
                "TextureNprTramsissiveColor1": [0.26, 0.16, 0.06, 0.0],
            },
        ),
        (
            r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_backpack.vmat_c",
            {
                "g_vSelfIllumTint1": [0.0, 0.0, 0.0, 0.0],
                "g_vSolidOutlineTint1": [0.22, 0.12, 0.04, 0.0],
                "TextureNprTramsissiveColor1": [0.34, 0.16, 0.04, 0.0],
            },
        ),
        (
            r"models/heroes_staging/kelvin/materials/kelvin_gun.vmat_c",
            {
                "g_vSelfIllumTint1": [1.0, 0.52, 0.06, 0.0],
                "g_vSolidOutlineTint1": [0.12, 0.18, 0.06, 0.0],
            },
        ),
    ]
    for rel, vecs in vmat_jobs:
        src = os.path.join(RAW_DIR, rel.replace("/", os.sep))
        out = os.path.join(BUILD_DIR, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(src, "rb") as f:
            b = f.read()
        edited = kv3_tool.edit_vmat(b, vector_overrides=vecs)
        with open(out, "wb") as f:
            f.write(edited)
        print("Packed VMAT:", rel)


if __name__ == "__main__":
    main()
