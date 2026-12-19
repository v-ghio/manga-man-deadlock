"""Build all 4 Skill visual overhauls + Weapon FX + models/materials/particles into build/."""

import glob
import colorsys
import os
import struct
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtex_packer
import kv3_tool
import preview_3d
import config
import mango_arena_art
import mango_beam_art
import mango_branch_art
import mango_burst_art
import mango_floor_art
import mango_dome
import mango_grenade
import mango_hanging
import particle_tweaks
from scipy.ndimage import distance_transform_edt

BASE_DIR = config.BASE_DIR
RAW_DIR = config.RAW_DIR
DEC_DIR = config.DEC_DIR
TEX_DIR = config.TEX_DIR
BUILD_DIR = config.BUILD_DIR
S2V_CLI = config.S2V_CLI



def height_to_normal_roughness(rgb: np.ndarray, roughness_val: int = 165, strength: float = 2.4) -> Image.Image:
    """Convert albedo luminance into a Source 2 NormalRoughness map (Normal XY in RG, Z in B, Roughness in Alpha)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * strength
    nz = np.ones_like(gx)
    length = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    nx = np.clip(((-gx / length) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    ny = np.clip(((-gy / length) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    bz = np.clip(((nz / length) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    aa = np.full_like(nx, roughness_val, dtype=np.uint8)
    return Image.fromarray(np.dstack([nx, ny, bz, aa]), mode="RGBA")


def save_raw_or_build(rel: str, data: bytes) -> None:
    out = os.path.join(BUILD_DIR, rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(data)


def redirect_vmdl_material(raw_rel: str, build_rel: str, old_mat: str, new_mat: str) -> None:
    """Redirect material reference inside a compiled .vmdl_c (RERL + MDAT) and verify via S2V glTF export."""
    b = open(os.path.join(RAW_DIR, raw_rel.replace("/", os.sep)), "rb").read()
    hdr_ver, res_ver, blocks = kv3_tool.parse_resource(b)
    new_blocks = []
    for bt, bd in blocks:
        if bt == "RERL":
            refs = kv3_tool.parse_rerl(bd)
            nrefs = [
                (kv3_tool.murmurhash64b(new_mat.lower().encode("utf-8"), 0xEDABCDEF), new_mat)
                if p.lower() == old_mat.lower()
                else (rid, p)
                for rid, p in refs
            ]
            new_blocks.append(("RERL", kv3_tool.build_rerl(nrefs)))
        elif bt == "MDAT":
            fg, _v, _cm, root = kv3_tool.decode_kv3(bd)
            kv3_tool._replace_strings_recursive(root, {old_mat: new_mat})
            new_blocks.append(("MDAT", kv3_tool.encode_kv3_v5(fg, root, compress=True)))
        else:
            new_blocks.append((bt, bd))
    mod_bytes = kv3_tool.build_resource(hdr_ver, res_ver, new_blocks)
    save_raw_or_build(build_rel, mod_bytes)
    out_p = os.path.join(BUILD_DIR, build_rel.replace("/", os.sep))
    chk_glb = os.path.join(TEX_DIR, os.path.basename(build_rel) + "_check.glb")
    chk = subprocess.run([S2V_CLI, "-i", out_p, "-o", chk_glb, "--gltf_export_format", "glb"], capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError(f"Modified VMDL {build_rel} failed S2V check: {chk.stderr}")
    print(f"Verified modified {build_rel} -> {new_mat} OK!")


def build_sprite_helpers() -> None:
    """Build custom sprite sheets, the mango flare and the 3D colorwarp LUT to eliminate all icy-blue sprites."""
    tpl_512 = os.path.join(RAW_DIR, r"materials/particle/ice_surface_color_psd_a64f473d.vtex_c")
    tpl_snow = os.path.join(RAW_DIR, r"materials/particle/snowflake/snowflake_color.vtex_c")
    tpl_snow_nrm = os.path.join(RAW_DIR, r"materials/particle/snowflake/snowflake_normal.vtex_c")

    # 1b. Smooth domed droplet normal sheet (1024x512, matches snowflake_normal SHEET) - ZERO snowflake crystals!
    yy_n, xx_n = np.mgrid[0:512, 0:1024].astype(np.float32)
    nx_map = np.zeros((512, 1024), dtype=np.float32)
    ny_map = np.zeros((512, 1024), dtype=np.float32)
    for cx, cy, rad in [(256.0, 260.0, 175.0), (768.0, 265.0, 175.0)]:
        dx = (xx_n - cx) / rad
        dy = (yy_n - cy) / rad
        r2 = dx * dx + dy * dy
        mask = r2 < 1.0
        fall = np.clip(1.0 - r2[mask], 0.0, 1.0)
        nx_map[mask] += dx[mask] * fall * 0.55
        ny_map[mask] += dy[mask] * fall * 0.55
    nz_map = np.sqrt(np.clip(1.0 - nx_map * nx_map - ny_map * ny_map, 0.0, 1.0))
    nrm_drop_arr = np.stack([
        np.clip((nx_map * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny_map * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz_map * 0.5 + 0.5) * 255.0, 0, 255),
        np.full((512, 1024), 255.0, dtype=np.float32),
    ], axis=-1).astype(np.uint8)
    vtex_packer.pack_vtex_file(
        tpl_snow_nrm,
        Image.fromarray(nrm_drop_arr, mode="RGBA"),
        os.path.join(BUILD_DIR, r"materials/particle/abilities/kelvin/mango_droplet_normal.vtex_c"),
        srgb=False,
    )

    # 1. Mango droplet 2-frame sprite sheet (1024x512, matches snowflake_color SHEET)
    sheet_drop = Image.new("RGBA", (1024, 512), (0, 0, 0, 0))
    dr = ImageDraw.Draw(sheet_drop)
    # Frame 0 (left 512x512): plump golden-orange mango juice drop
    dr.polygon([(256, 48), (370, 240), (390, 340), (340, 445), (256, 472), (172, 445), (122, 340), (142, 240)], fill=(255, 165, 22, 255))
    dr.ellipse([135, 225, 377, 468], fill=(255, 175, 26, 255))
    dr.ellipse([185, 255, 245, 355], fill=(255, 232, 110, 255))
    # Frame 1 (right 512x512): splash droplet cluster
    dr.ellipse([660, 145, 895, 390], fill=(255, 152, 18, 255))
    dr.ellipse([700, 180, 785, 275], fill=(255, 228, 105, 255))
    dr.ellipse([595, 95, 650, 150], fill=(255, 185, 30, 230))
    dr.ellipse([885, 355, 945, 415], fill=(255, 170, 25, 230))
    vtex_packer.pack_vtex_file(
        tpl_snow,
        sheet_drop,
        os.path.join(BUILD_DIR, r"materials/particle/abilities/kelvin/mango_droplet_sheet.vtex_c"),
        srgb=True,
    )

    # 2. Skill 2's foliage (mango_branch_art.py), both 1024x512 with the snowflake sheet's 2 one-frame sequences:
    #    mango_leaf_sheet = a twig with alternate long leaves / one with young copper leaves (never a fan),
    #    mango_leaf_fall = one green mango leaf / one going yellow (falling and drifting leaves, leaf litter)
    for name, arr in (("mango_leaf_sheet", mango_branch_art.twig_sheet()), ("mango_leaf_fall", mango_branch_art.leaf_sheet())):
        img = Image.fromarray(arr, mode="RGBA")
        img.save(os.path.join(TEX_DIR, f"skill2_{name}.png"))
        vtex_packer.pack_vtex_file(tpl_snow, img, os.path.join(BUILD_DIR, rf"materials/particle/abilities/kelvin/{name}.vtex_c"), srgb=True)

    # 3. Radial Glow Flare (512x512): mango_flare (golden-orange). Skill 3's textures come from build_skill_3.
    yy, xx = np.mgrid[0:512, 0:512]
    dist = np.sqrt((xx - 255.5) ** 2 + (yy - 255.5) ** 2) / 250.0
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    core = np.clip(1.0 - dist * 2.1, 0.0, 1.0) ** 1.6

    mf_rgb = np.stack([
        np.clip(255.0 * glow + 255.0 * core, 0, 255),
        np.clip(150.0 * glow + 230.0 * core, 0, 255),
        np.clip(20.0 * glow + 90.0 * core, 0, 255),
    ], axis=-1).astype(np.uint8)
    mf_rgba = np.dstack([mf_rgb, np.clip(glow * 255.0, 0, 255).astype(np.uint8)])
    vtex_packer.pack_vtex_file(tpl_512, Image.fromarray(mf_rgba, mode="RGBA"), os.path.join(BUILD_DIR, r"materials/particle/abilities/kelvin/mango_flare.vtex_c"), srgb=True)

    # 4. 3D Colorwarp LUT (32x32x4 RGBA8888): warm golden-orange mango juice tint instead of frostbite blue
    lut_tpl = open(os.path.join(RAW_DIR, r"materials/models/statuseffects/colorwarp_frosty_effigy_dire.vtex_c"), "rb").read()
    info = vtex_packer.parse_vtex_header(lut_tpl)
    hdr = bytearray(lut_tpl[: info["file_size"]])
    lut_raw = np.frombuffer(lut_tpl[info["file_size"] :], dtype=np.uint8).reshape(32 * 32 * 4, 4).astype(np.float32)
    # The frost LUT is a strong blue at every brightness, which is why it reads on any hero; a soft warm shift of it
    # came out as browns and olives that vanish on most heroes. So each texel's brightness goes onto a saturated
    # juice ramp instead: deep orange in the dark, mango orange in the middle, golden yellow in the light (alpha kept).
    lum = (0.299 * lut_raw[:, 0] + 0.587 * lut_raw[:, 1] + 0.114 * lut_raw[:, 2]) / 255.0
    stops = [0.0, 0.15, 0.35, 0.60, 0.85, 1.0]
    juice = np.array([(120, 44, 8), (196, 84, 12), (240, 136, 24), (255, 190, 60), (255, 228, 140), (255, 236, 170)],
                     np.float32)
    new_lut = lut_raw.copy()
    for c in range(3):
        new_lut[:, c] = np.interp(lum, stops, juice[:, c])
    struct.pack_into("<4f", hdr, info["data_off"] + 4, 0.72, 0.36, 0.06, 1.0)
    save_raw_or_build(r"materials/particle/abilities/kelvin/colorwarp_mango_juice.vtex_c", bytes(hdr) + new_lut.astype(np.uint8).tobytes())
    print("Built sprite sheets, flare and 3D colorwarp LUT!")


def build_skill_1() -> None:
    print("=== Building Skill 1: Manga de verdade & Estouro de Suco (gotas, coroa na borda, poca na area toda) ===")
    tpl_512 = os.path.join(RAW_DIR, r"materials/particle/ice_surface_color_psd_a64f473d.vtex_c")
    tpl_lower = os.path.join(RAW_DIR, r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_color_png_10a75f59.vtex_c")
    vmat_lower = open(os.path.join(RAW_DIR, r"models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_lower.vmat_c"), "rb").read()
    lower_color = "models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_color_png_10a75f59.vtex"
    lower_normal = "models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_normal_png_bea69c54.vtex"
    lower_vmat = "models/heroes_staging/kelvin_explorer/materials/kelvin_explorer_lower.vmat"
    flat_normal = "materials/default/default_normal_tga_7be61377.vtex"

    # 1. The gun's bullets keep the plain mango-orange material (kelvin_mango_bomb.vmat).
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz]
    t = yy / float(sz - 1)
    mr = np.clip(225.0 + 28.0 * np.sin(t * np.pi), 0, 255)
    mg = np.clip(55.0 + 165.0 * np.power(t, 0.85), 0, 255)
    mb = np.clip(18.0 + 18.0 * t, 0, 255)
    noise = 8.0 * np.sin(xx * 0.09) * np.cos(yy * 0.09)
    mango_rgb = np.stack([np.clip(mr + noise, 0, 255), np.clip(mg + noise, 0, 255), np.clip(mb, 0, 255)], axis=-1).astype(np.uint8)
    mango_rgb_2k = Image.fromarray(mango_rgb, mode="RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    mango_rgba_2k = np.dstack([np.asarray(mango_rgb_2k), np.zeros((2048, 2048), dtype=np.uint8)])
    mango_img = Image.fromarray(mango_rgba_2k, mode="RGBA")
    mango_img.save(os.path.join(TEX_DIR, "skill1_mango_bomb_color.png"))
    vtex_packer.pack_vtex_file(tpl_lower, mango_img, os.path.join(BUILD_DIR, r"models/abilities/materials/kelvin_mango_bomb_color.vtex_c"), srgb=True)
    mango_vmat = kv3_tool.edit_vmat(
        vmat_lower,
        texture_swaps={
            lower_color: "models/abilities/materials/kelvin_mango_bomb_color.vtex",
            lower_normal: flat_normal,
            lower_vmat: "models/abilities/materials/kelvin_mango_bomb.vmat",
        },
        vector_overrides={
            "g_vColorTint1": [1.0, 1.0, 1.0, 1.0],
            "g_vSolidOutlineTint1": [0.45, 0.18, 0.02, 0.0],
            "TextureNprTramsissiveColor1": [0.45, 0.24, 0.04, 0.0],
        },
    )
    save_raw_or_build(r"models/abilities/materials/kelvin_mango_bomb.vmat_c", mango_vmat)
    redirect_vmdl_material(
        r"models/abilities/kelvin_ice_projectile_model.vmdl_c",
        r"models/abilities/kelvin_ice_projectile_model.vmdl_c",
        "models/abilities/materials/ice_shard.vmat",
        "models/abilities/materials/kelvin_mango_bomb.vmat",
    )

    # 2. The grenade: the canister becomes a real ripe mango (stalk and one long leaf) with its own material.
    grenade_rgba = mango_grenade.paint_colour()
    Image.fromarray(grenade_rgba, mode="RGBA").save(os.path.join(TEX_DIR, "skill1_mango_grenade_color.png"))
    vtex_packer.pack_vtex_file(tpl_lower, Image.fromarray(grenade_rgba, mode="RGBA"),
                               os.path.join(BUILD_DIR, mango_grenade.COLOR_TEXTURE.replace("/", os.sep) + "_c"), srgb=True)
    save_raw_or_build(
        mango_grenade.MATERIAL + "_c",
        kv3_tool.edit_vmat(
            vmat_lower,
            texture_swaps={lower_color: mango_grenade.COLOR_TEXTURE, lower_normal: flat_normal, lower_vmat: mango_grenade.MATERIAL},
            vector_overrides={
                "g_vColorTint1": [1.0, 1.0, 1.0, 1.0],
                "g_vAlbedoContrastSaturationBrightness1": [1.0, 1.0, 0.95, 0.0],  # the outfit's 0.75 would dull the fruit
                "g_vSolidOutlineTint1": [0.34, 0.10, 0.04, 0.0],
                "TextureNprTramsissiveColor1": [0.5, 0.26, 0.05, 0.0],
            },
        ),
    )
    bomb_rel = r"models/abilities/kelvin_fx_bomb_model.vmdl_c"
    bomb_out = os.path.join(BUILD_DIR, bomb_rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(bomb_out), exist_ok=True)
    rep = mango_grenade.write_model(os.path.join(RAW_DIR, bomb_rel.replace("/", os.sep)), bomb_out)
    chk_glb = os.path.join(TEX_DIR, "kelvin_fx_bomb_model.vmdl_c_check.glb")
    chk = subprocess.run([S2V_CLI, "-i", bomb_out, "-o", chk_glb, "--gltf_export_format", "glb"], capture_output=True, text=True)
    if chk.returncode != 0:
        raise RuntimeError(f"The mango grenade model failed the S2V check: {chk.stderr}")
    print(f"Mango grenade: {rep['vertices']} vertices, {rep['triangles']} triangles ({rep['old_material']} -> {mango_grenade.MATERIAL}) OK!")

    orig_bfx = np.asarray(Image.open(os.path.join(DEC_DIR, r"models/heroes_staging/kelvin/materials/kelvin_bomb_fx_color_png_a69a19a0.png")).convert("RGBA"))
    bfx_lum = np.clip((0.299 * orig_bfx[..., 0] + 0.587 * orig_bfx[..., 1] + 0.114 * orig_bfx[..., 2]) / 180.0, 0.45, 1.25)
    bfx_rgb = np.stack([248 * np.power(bfx_lum, 0.7), 128 * bfx_lum, 18 * bfx_lum], axis=-1)
    bfx_rgba = np.dstack([np.clip(bfx_rgb, 0, 255).astype(np.uint8), orig_bfx[..., 3]])
    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"models/heroes_staging/kelvin/materials/kelvin_bomb_fx_color_png_a69a19a0.vtex_c"),
        Image.fromarray(bfx_rgba, mode="RGBA"),
        os.path.join(BUILD_DIR, r"models/heroes_staging/kelvin/materials/kelvin_bomb_fx_color_png_a69a19a0.vtex_c"),
        srgb=True,
    )

    # 3. The burst: juice drops and the juice crown (sprites), the puddle over the whole area, the bubble's juice film.
    art = {name: mango_beam_art.to_image(painter()) for name, painter in mango_burst_art.TEXTURES.items()}
    for name, img in art.items():
        img.save(os.path.join(TEX_DIR, f"skill1_{name}.png"))
    for name in ("mango_juice_drop", "mango_juice_crown"):
        vtex_packer.pack_vtex_file(tpl_512, art[name], os.path.join(BUILD_DIR, r"materials/particle/abilities/kelvin", f"{name}.vtex_c"), srgb=True)
    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"materials/particle/ground/ground_frost_projected_psd_6ed4c641.vtex_c"),
        art["mango_juice_puddle"],
        os.path.join(BUILD_DIR, r"materials/particle/abilities/kelvin/mango_juice_ground_projected.vtex_c"),
        srgb=True,
    )
    gp_vmat = open(os.path.join(RAW_DIR, r"materials/particle/abilities/kelvin/kelvin_ice_grenade_ground_projected.vmat_c"), "rb").read()
    save_raw_or_build(
        r"materials/particle/abilities/kelvin/kelvin_ice_grenade_ground_projected.vmat_c",
        kv3_tool.edit_vmat(
            gp_vmat,
            texture_swaps={"materials/particle/ground/ground_frost_projected_psd_6ed4c641.vtex": "materials/particle/abilities/kelvin/mango_juice_ground_projected.vtex"},
            vector_overrides={"TextureColor": [1.0, 1.0, 1.0, 1.0], "g_vColorTint": [1.0, 1.0, 1.0, 0.0]},  # the art has its colours
        ),
    )
    vtex_packer.pack_vtex_file(tpl_512, art["mango_juice_film"],
                               os.path.join(BUILD_DIR, r"materials/particle/abilities/kelvin/mango_juice_surface.vtex_c"), srgb=True)
    for rel_ex in [
        r"materials/models/particle/kelvin_ice_grenade_explosion_model_v2.vmat_c",
        r"materials/models/particle/kelvin_ice_grenade_explosion_model.vmat_c",
    ]:
        ex_b = open(os.path.join(RAW_DIR, rel_ex.replace("/", os.sep)), "rb").read()
        save_raw_or_build(
            rel_ex,
            kv3_tool.edit_vmat(
                ex_b,
                texture_swaps={
                    "materials/particle/ice_surface_color_psd_a64f473d.vtex": "materials/particle/abilities/kelvin/mango_juice_surface.vtex",
                    "models/abilities/materials/ice_dome_rough_psd_be31a7c5.vtex": flat_normal,  # no ice relief
                },
                vector_overrides={"g_vHighlightTint1": [1.0, 0.65, 0.08, 0.0], "g_vSelfIllumTint1": [1.0, 0.72, 0.16, 0.0]},
            ),
        )


def build_skill_2() -> None:
    kind = config.SKILL2_FLOOR
    label = {"casca": "casca de manga madura com o adesivo 7K", "galho": "casca de galho velho"}.get(kind, kind)
    print(f"=== Building Skill 2: Galho Carregado (chao: {label}; raminhos, folhas e mangas penduradas) ===")
    # The path's floor (mango_floor_art): config.SKILL2_FLOOR picks the ripe mango skin ("casca") or the bark of an
    # old mango branch ("galho"). The colour map's alpha is metalness (none). The normal maps are hemi-octahedral
    # with the roughness in B, the way the game compiles its own: written as plain XYZ they read flat and matte.
    fl = mango_floor_art.floor(kind, sticker_path=os.path.join(config.ASSETS_DIR, "mango_pack_sticker_7k.png"))
    rgba = fl["color"]
    tile = rgba[..., :3]
    Image.fromarray(rgba, mode="RGBA").save(os.path.join(TEX_DIR, "skill2_ice_path_color.png"))
    if kind == "galho":
        print(f"  casca: mofo branco em {fl['cover'].mean() * 100:.1f}% da textura")
    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"models/abilities/materials/ice_path_color_png_5abfa2f6.vtex_c"),
        Image.fromarray(rgba, mode="RGBA"),
        os.path.join(BUILD_DIR, r"models/abilities/materials/ice_path_color_png_5abfa2f6.vtex_c"),
        srgb=True,
    )
    nrm = Image.fromarray(fl["normal"], mode="RGBA")
    nrm.save(os.path.join(TEX_DIR, "skill2_ice_path_normal.png"))
    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"models/abilities/materials/ice_path_normal_png_61af9252.vtex_c"),
        nrm,
        os.path.join(BUILD_DIR, r"models/abilities/materials/ice_path_normal_png_61af9252.vtex_c"),
        srgb=False,
    )
    ip_b = open(os.path.join(RAW_DIR, r"models/abilities/materials/ice_path.vmat_c"), "rb").read()
    save_raw_or_build(
        r"models/abilities/materials/ice_path.vmat_c",
        kv3_tool.edit_vmat(
            ip_b,
            vector_overrides={
                "g_vCloakColorTint1": [0.92, 0.86, 0.74, 1.0],
                "g_vColorTint1": [1.0, 1.0, 1.0, 1.0],
                "g_vDetailColorTint1": [1.0, 0.97, 0.90, 0.0],
                "g_vSelfIllumTint1": [0.70, 0.60, 0.46, 1.0],  # warm, so the path stays easy to see without going green
            },
            scalar_overrides={
                "g_flSelfIllumScale1": 0.22,
                "g_flSelfIllumAlbedoFactor1": 1.0,
            },
        ),
    )

    # The icicle material (used under the path): the same bark on a texture of its own, instead of the ice. Its
    # alpha is the vanilla one when the decompiled texture is there (the material is alpha-tested), else solid.
    icicle_rel = r"models/abilities/materials/ice_path_icicle.vmat_c"
    icicle_src = os.path.join(RAW_DIR, icicle_rel.replace("/", os.sep))
    if os.path.isfile(icicle_src):
        under_rel = "models/abilities/materials/kelvin_branch_under_color.vtex"
        alpha = np.full(tile.shape[:2], 255, dtype=np.uint8)
        van_png = os.path.join(DEC_DIR, r"models/abilities/materials/ice_path_color_png_8a9655eb.png".replace("/", os.sep))
        if os.path.isfile(van_png):
            va = np.asarray(Image.open(van_png).convert("RGBA"))[..., 3]
            alpha = cv2.resize(va, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_LINEAR)
            print("  casca de baixo: alfa original dos pingentes mantido")
        vtex_packer.pack_vtex_file(
            os.path.join(RAW_DIR, r"models/abilities/materials/ice_path_color_png_5abfa2f6.vtex_c"),
            Image.fromarray(np.dstack([tile, alpha]), mode="RGBA"),
            os.path.join(BUILD_DIR, under_rel.replace("/", os.sep) + "_c"),
            srgb=True,
        )
        save_raw_or_build(
            icicle_rel,
            kv3_tool.edit_vmat(
                open(icicle_src, "rb").read(),
                texture_swaps={
                    "models/abilities/materials/ice_path_color_png_8a9655eb.vtex": under_rel,
                    "models/abilities/materials/ice_path_color_png_5abfa2f6.vtex": under_rel,
                },
                vector_overrides={
                    "g_vCloakColorTint1": [0.92, 0.86, 0.74, 0.0],
                    "g_vColorTint1": [0.96, 0.92, 0.86, 1.0],
                    "g_vSelfIllumTint1": [0.70, 0.60, 0.46, 0.0],
                },
                scalar_overrides={"g_flCloakIntensity1": 0.0},  # solid bark, not refracting ice
            ),
        )
    else:
        print("  [WARN] ice_path_icicle.vmat_c nao encontrado: a parte de baixo do caminho fica como no jogo")

    # The decals on and under the path: the same floor on a lobed, soft-edged patch with its own relief, instead of
    # a flat beige square (the overlapping squares made hard polygons). Under the floating pieces it is darker, a
    # shade. The ult's ground ring textures are only used as templates (same size and formats), not changed here.
    dec_col = "materials/particle/abilities/kelvin/mango_path_decal_color.vtex"
    dec_nrm = "materials/particle/abilities/kelvin/mango_path_decal_normal.vtex"
    proj = r"materials/particle/projected/kelvin_ice_dome_projected_psd_"
    for img, tpl, rel_t, srgb in [(fl["decal"], "b5785889", dec_col, True), (fl["decal_normal"], "d86c1818", dec_nrm, False)]:
        vtex_packer.pack_vtex_file(os.path.join(RAW_DIR, (proj + tpl + ".vtex_c").replace("/", os.sep)),
                                   Image.fromarray(img, mode="RGBA"),
                                   os.path.join(BUILD_DIR, rel_t.replace("/", os.sep) + "_c"), srgb=srgb)
    Image.fromarray(fl["decal"], mode="RGBA").save(os.path.join(TEX_DIR, "skill2_path_decal.png"))
    for rel_p, tint in [
        (r"materials/particle/abilities/kelvin_ice_path_ground_projected.vmat_c", [1.0, 1.0, 1.0, 0.0]),
        (r"materials/particle/abilities/kelvin_ice_path_thinker_projected.vmat_c", [0.55, 0.55, 0.55, 0.0]),
    ]:
        pb = open(os.path.join(RAW_DIR, rel_p.replace("/", os.sep)), "rb").read()
        save_raw_or_build(
            rel_p,
            kv3_tool.edit_vmat(
                pb,
                texture_swaps={
                    "materials/particle/pool_01_trans_tga_1f5c97d0.vtex": dec_col,
                    "materials/blends/rock_snow_01_normal_psd_8dbb636b.vtex": dec_nrm,
                    "materials/blends/dirt_rocks_04_normal_psd_70e30d3.vtex": dec_nrm,
                },
                vector_overrides={"g_vColorTint": tint},
            ),
        )

    # The mangoes hanging under the path (particle_tweaks points kelvin_ice_path_thinker_icicle at this model):
    # a copy of the bomb model's file with a new mesh and name, on the grenade's material (built by Skill 1)
    out_rel = mango_hanging.MODEL + "_c"
    out_p = os.path.join(BUILD_DIR, out_rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    info = mango_hanging.write_model(os.path.join(RAW_DIR, r"models/abilities/kelvin_fx_bomb_model.vmdl_c"), out_p)
    chk_glb = os.path.join(TEX_DIR, "kelvin_hanging_mango_check.glb")
    chk = subprocess.run([S2V_CLI, "-i", out_p, "-o", chk_glb, "--gltf_export_format", "glb"], capture_output=True, text=True)
    if chk.returncode != 0 or not os.path.isfile(chk_glb):
        raise RuntimeError(f"Hanging mango model failed S2V check: {chk.stderr}")
    print(f"  mangas penduradas: {info['vertices']} vertices, {info['triangles']} triangulos ... OK!")


def build_skill_3() -> None:
    print("=== Building Skill 3: Jato de Suco de Manga Passada (pof de mofo, mosquinhas) ===")
    # All Skill 3 particle textures are 512x512 BC7 with mips, packed from the same vanilla template.
    # The particle edits that use them run in recolor_all_particles (particle_tweaks.py).
    tpl_512 = os.path.join(RAW_DIR, r"materials/particle/ice_surface_color_psd_a64f473d.vtex_c")
    # The surfing mangoes were dropped: the build folder is kept between runs, so delete what earlier builds left
    for old in (r"particles/abilities/kelvin/kelvin_ice_beam_mangos.vpcf_c",
                r"materials/particle/abilities/kelvin/rotten_mango_surfer.vtex_c"):
        old_p = os.path.join(BUILD_DIR, old.replace("/", os.sep))
        if os.path.exists(old_p):
            os.remove(old_p)
    arts = {}
    for name, paint in mango_beam_art.TEXTURES.items():
        arts[name] = paint()
        img = mango_beam_art.to_image(arts[name])
        img.save(os.path.join(TEX_DIR, f"skill3_{name}.png"))
        vtex_packer.pack_vtex_file(
            tpl_512, img, os.path.join(BUILD_DIR, rf"materials/particle/abilities/kelvin/{name}.vtex_c"), srgb=True
        )

    # Beam shield surface: the same juice ribbons, running across instead of along
    shield = np.ascontiguousarray(np.rot90(arts["rotten_mango_beam"]))
    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"models/abilities/materials/kelvin_ice_beam_shield_trans_psd_279d3e46.vtex_c"),
        mango_beam_art.to_image(shield),
        os.path.join(BUILD_DIR, r"models/abilities/materials/kelvin_ice_beam_shield_trans_psd_279d3e46.vtex_c"),
        srgb=True,
    )
    bs_b = open(os.path.join(RAW_DIR, r"models/abilities/materials/kelvin_ice_beam_shield.vmat_c"), "rb").read()
    save_raw_or_build(
        r"models/abilities/materials/kelvin_ice_beam_shield.vmat_c",
        kv3_tool.edit_vmat(
            bs_b,
            vector_overrides={
                "TextureColor1": [0.96, 0.66, 0.20, 0.0],
                "g_vDetailColorTint1": [0.98, 0.80, 0.40, 0.0],
                "g_vHighlightTint1": [1.0, 0.86, 0.50, 0.0],
                "g_vSelfIllumTint1": [1.0, 0.72, 0.28, 0.0],
            },
        ),
    )


def _bake_giant_mango_dome(size: int = 2048) -> tuple[np.ndarray, Image.Image]:
    """Bake a 3D-seamless Giant Mango Fruit (orange skin, speckles, top green stem & leaves) onto aligned_sphere_fx_model UVs."""
    glb_path = os.path.join(DEC_DIR, r"models/particle/aligned_sphere_fx_model.glb")
    prims = preview_3d.load_glb(glb_path)
    _, pos, _, uv, inds = prims[0]

    # Vertex unit directions on sphere: glTF +Y is Source2 +Z (top pole of Ult dome)
    p_len = np.linalg.norm(pos, axis=1, keepdims=True) + 1e-8
    p_unit = (pos / p_len).astype(np.float32)

    uv_px = np.empty_like(uv, dtype=np.float32)
    uv_px[:, 0] = uv[:, 0] * (size - 1)
    uv_px[:, 1] = uv[:, 1] * (size - 1)

    dir_map = np.zeros((size, size, 3), dtype=np.float32)
    cov = np.zeros((size, size), dtype=bool)

    for tri in inds:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ax, ay = float(uv_px[a, 0]), float(uv_px[a, 1])
        bx, by = float(uv_px[b, 0]), float(uv_px[b, 1])
        cx, cy = float(uv_px[c, 0]), float(uv_px[c, 1])

        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-6:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(size - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(size - 1, int(np.ceil(max(ay, by, cy))))
        if x1 < x0 or y1 < y0:
            continue

        inv_d = 1.0 / denom
        px = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
        py = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        w0 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) * inv_d
        w1 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        dx = w0[inside] * p_unit[a, 0] + w1[inside] * p_unit[b, 0] + w2[inside] * p_unit[c, 0]
        dy = w0[inside] * p_unit[a, 1] + w1[inside] * p_unit[b, 1] + w2[inside] * p_unit[c, 1]
        dz = w0[inside] * p_unit[a, 2] + w1[inside] * p_unit[b, 2] + w2[inside] * p_unit[c, 2]
        nlen = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-8
        sub_dir = dir_map[y0 : y1 + 1, x0 : x1 + 1]
        sub_dir[inside, 0] = dx / nlen
        sub_dir[inside, 1] = dy / nlen
        sub_dir[inside, 2] = dz / nlen
        cov[y0 : y1 + 1, x0 : x1 + 1][inside] = True

    # Voronoi fill uncovered UV gutter pixels from nearest valid triangle texel so mipmaps never bleed black
    if not np.all(cov):
        _, nearest_idx = distance_transform_edt(~cov, return_indices=True)
        dir_map = dir_map[nearest_idx[0], nearest_idx[1]]

    ux = dir_map[..., 0]
    uy = dir_map[..., 1]  # Vertical axis (+1 = top pole, -1 = bottom pole)
    uz = dir_map[..., 2]
    phi = np.arctan2(uz, ux)

    # 1. Stylized painterly Mango Skin (predominantly vibrant orange with warm red-coral blush & sunny gold base)
    # Multi-harmonic spherical skin texture (completely seamless across 3D directions)
    grain = (
        0.45 * np.sin(ux * 22.0 + uz * 18.0 + 0.5 * np.sin(uy * 16.0))
        + 0.35 * np.cos(uz * 31.0 - ux * 27.0 + uy * 19.0)
        + 0.20 * np.sin((ux * 0.7 + uz * 0.7) * 52.0 + uy * 38.0)
    )
    blush_dir = np.clip(0.5 + 0.5 * (ux * 0.82 + uz * 0.57), 0.0, 1.0) ** 1.6
    blush_band = blush_dir * np.clip((uy + 0.05) / 0.80, 0.0, 1.0) * np.clip((0.94 - uy) / 0.25, 0.0, 1.0)
    gold_base = np.clip((0.28 - uy) / 0.90, 0.0, 1.0)

    # Core ripe mango orange (#FF800E) -> coral blush (#F24B16) -> lower golden yellow (#FFBE22)
    r_ch = np.full((size, size), 255.0, dtype=np.float32)
    g_ch = 132.0 + grain * 14.0 + gold_base * 62.0 - blush_band * 56.0
    b_ch = 14.0 + np.clip(grain, 0.0, 1.0) * 14.0 + gold_base * 20.0 + blush_band * 10.0

    # Subtle vertical fiber streaks near shoulders
    fiber = 0.5 + 0.5 * np.sin(phi * 28.0 + 3.0 * uy)
    g_ch += (fiber - 0.5) * 12.0 * np.clip(uy, 0.0, 1.0)

    # Scalar height field for 3D-consistent normal map
    height = (0.08 * grain + 0.04 * fiber).astype(np.float32)

    # 2. Uniform 3D Fibonacci-sphere speckles ("bolinhas ao redor")
    rng = np.random.default_rng(77)
    n_dots = 260
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    dot_cos_max_pale = []
    dot_vecs = []
    dot_rads = []
    dot_types = []
    for k in range(n_dots):
        # Spread uniformly from lower sides up to top shoulder (avoid stem overlap)
        t = (k + 0.5) / n_dots
        dy_k = -0.45 + t * 1.24  # -0.45 .. +0.79
        if abs(dy_k) > 0.98:
            continue
        r_xy = np.sqrt(max(0.0, 1.0 - dy_k * dy_k))
        ang = k * golden_angle + float(rng.uniform(-0.18, 0.18))
        vx = float(r_xy * np.cos(ang))
        vz = float(r_xy * np.sin(ang))
        dot_vecs.append((vx, float(dy_k), vz))
        dot_rads.append(float(rng.uniform(0.020, 0.038)))
        dot_types.append(int(rng.integers(0, 3)))  # 0/1: bright gold lenticel, 2: warm amber freckle

    # Evaluate dot coverage in vectorized chunks
    cos_all = np.full((size, size), -1.0, dtype=np.float32)
    dot_kind = np.zeros((size, size), dtype=np.uint8)
    for (vx, vy, vz), ang_rad, dtype in zip(dot_vecs, dot_rads, dot_types):
        d = ux * vx + uy * vy + uz * vz
        c_edge = float(np.cos(ang_rad))
        halo_edge = float(np.cos(ang_rad * 1.32))
        mask_halo = d > halo_edge
        if not np.any(mask_halo):
            continue
        t_val = np.clip((d[mask_halo] - halo_edge) / max(1e-5, 1.0 - halo_edge), 0.0, 1.0)
        # Soft amber rim then bright gold/honey dot core
        if dtype != 2:
            # Golden lenticel dot with warm orange-brown outline
            rim = np.clip((d[mask_halo] - halo_edge) / max(1e-5, c_edge - halo_edge), 0.0, 1.0)
            core = np.clip((d[mask_halo] - c_edge) / max(1e-5, 1.0 - c_edge) * 3.0, 0.0, 1.0)
            ring_w = rim * (1.0 - core) * 0.65
            r_ch[mask_halo] = r_ch[mask_halo] * (1.0 - ring_w) + 195.0 * ring_w
            g_ch[mask_halo] = g_ch[mask_halo] * (1.0 - ring_w) + 84.0 * ring_w
            b_ch[mask_halo] = b_ch[mask_halo] * (1.0 - ring_w) + 12.0 * ring_w

            r_ch[mask_halo] = r_ch[mask_halo] * (1.0 - core) + 255.0 * core
            g_ch[mask_halo] = g_ch[mask_halo] * (1.0 - core) + 228.0 * core
            b_ch[mask_halo] = b_ch[mask_halo] * (1.0 - core) + 118.0 * core
            height[mask_halo] += core * 0.25
        else:
            core = np.clip((d[mask_halo] - c_edge) / max(1e-5, 1.0 - c_edge) * 2.5, 0.0, 1.0)
            r_ch[mask_halo] = r_ch[mask_halo] * (1.0 - core * 0.85) + 186.0 * (core * 0.85)
            g_ch[mask_halo] = g_ch[mask_halo] * (1.0 - core * 0.85) + 74.0 * (core * 0.85)
            b_ch[mask_halo] = b_ch[mask_halo] * (1.0 - core * 0.85) + 14.0 * (core * 0.85)
            height[mask_halo] -= core * 0.18
        dot_kind[mask_halo] = 1
        cos_all[mask_halo] = np.maximum(cos_all[mask_halo], t_val)

    # 3. Top Pole Crown: 6 Tropical Emerald Leaves + Scalloped Calyx + Woody-Green Mango Stem ("cabo verde em cima")
    leaf_mask = np.zeros((size, size), dtype=np.float32)
    vein_mask = np.zeros((size, size), dtype=np.float32)
    n_leaves = 6
    for k in range(n_leaves):
        phi0 = k * (2.0 * np.pi / n_leaves) + 0.15 * np.sin(k * 2.3)
        # Signed angular offset in [-pi, pi]
        dphi = np.arctan2(np.sin(phi - phi0 + 0.10 * np.sin((uy - 0.72) * 9.0)), np.cos(phi - phi0 + 0.10 * np.sin((uy - 0.72) * 9.0)))
        # Leaf spans uy from ~0.68 (tip) to 0.96 (base at calyx)
        t_len = np.clip((uy - 0.68) / (0.96 - 0.68), 0.0, 1.0)
        # Leaf silhouette half-width in radians: pointed tip at t_len=0, widest at t_len=0.45
        half_w = 0.26 * np.sin(np.pi * (t_len ** 0.72)) * (uy >= 0.68)
        in_leaf = (uy >= 0.68) & (uy <= 0.965) & (np.abs(dphi) < half_w)
        if np.any(in_leaf):
            dist_norm = np.abs(dphi[in_leaf]) / np.maximum(half_w[in_leaf], 1e-4)
            soft = np.clip((1.0 - dist_norm) * 5.0, 0.0, 1.0)
            leaf_mask[in_leaf] = np.maximum(leaf_mask[in_leaf], soft)
            vein = np.clip(1.0 - np.abs(dphi[in_leaf]) / 0.025, 0.0, 1.0) * (1.0 - t_len[in_leaf] * 0.2)
            vein_mask[in_leaf] = np.maximum(vein_mask[in_leaf], vein)

    # Dark crisp leaf border so green leaves pop cleanly off bright orange fruit
    leaf_border = np.clip(leaf_mask * 3.0, 0.0, 1.0) * (1.0 - np.clip((leaf_mask - 0.35) * 4.0, 0.0, 1.0))
    leaf_fill = np.clip((leaf_mask - 0.25) * 3.0, 0.0, 1.0)

    r_ch = r_ch * (1.0 - leaf_border) + 22.0 * leaf_border
    g_ch = g_ch * (1.0 - leaf_border) + 74.0 * leaf_border
    b_ch = b_ch * (1.0 - leaf_border) + 18.0 * leaf_border

    r_leaf = 46.0 + vein_mask * 105.0
    g_leaf = 166.0 + vein_mask * 64.0
    b_leaf = 38.0 + vein_mask * 36.0
    r_ch = r_ch * (1.0 - leaf_fill) + r_leaf * leaf_fill
    g_ch = g_ch * (1.0 - leaf_fill) + g_leaf * leaf_fill
    b_ch = b_ch * (1.0 - leaf_fill) + b_leaf * leaf_fill
    height += leaf_fill * 0.55 + vein_mask * 0.25

    # Scalloped green calyx star (uy > ~0.915)
    calyx_thresh = 0.918 + 0.018 * np.cos(6.0 * phi)
    calyx_blend = np.clip((uy - calyx_thresh) * 90.0, 0.0, 1.0)
    r_ch = r_ch * (1.0 - calyx_blend) + 42.0 * calyx_blend
    g_ch = g_ch * (1.0 - calyx_blend) + 128.0 * calyx_blend
    b_ch = b_ch * (1.0 - calyx_blend) + 28.0 * calyx_blend
    height += calyx_blend * 0.70

    # Central woody-green stem ("cabo verde em cima" at uy > 0.962) with fresh-cut light-green center
    stem_blend = np.clip((uy - 0.960) * 140.0, 0.0, 1.0)
    bark_rib = 0.5 + 0.5 * np.cos(8.0 * phi)
    r_stem = 62.0 + bark_rib * 28.0
    g_stem = 112.0 + bark_rib * 34.0
    b_stem = 28.0 + bark_rib * 12.0
    tip_cut = np.clip((uy - 0.986) * 180.0, 0.0, 1.0)
    r_stem = r_stem * (1.0 - tip_cut) + 148.0 * tip_cut
    g_stem = g_stem * (1.0 - tip_cut) + 216.0 * tip_cut
    b_stem = b_stem * (1.0 - tip_cut) + 64.0 * tip_cut
    r_ch = r_ch * (1.0 - stem_blend) + r_stem * stem_blend
    g_ch = g_ch * (1.0 - stem_blend) + g_stem * stem_blend
    b_ch = b_ch * (1.0 - stem_blend) + b_stem * stem_blend
    height += stem_blend * 1.15

    rgb = np.stack(
        [np.clip(r_ch, 0, 255), np.clip(g_ch, 0, 255), np.clip(b_ch, 0, 255)],
        axis=-1,
    ).astype(np.uint8)

    # Note: in ice_dome.vmat (pbr.vfx + F_CLOAK), Alpha of TextureColor1 is TextureMetalness1!
    # Keep Metalness low (26..48 on glossy fruit rind, 12 on leaves/stem) so low-FPS configs never turn dark/metallic!
    metal = (36.0 - 22.0 * np.clip(leaf_fill + stem_blend, 0.0, 1.0) + 14.0 * dot_kind).clip(10, 56).astype(np.uint8)
    dome_rgba = np.dstack([rgb, metal])

    # Tangent-space normal + roughness map computed cleanly from procedural height map
    nrm_img = height_to_normal_roughness(
        np.clip(height * 80.0 + 128.0, 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1),
        roughness_val=135,
        strength=2.6,
    )
    return dome_rgba, nrm_img


def _vmat_info(vmat_bytes: bytes) -> tuple[str, dict[str, str], dict[str, int]]:
    """(material name, {texture parameter: path}, {int parameter: value}) of a compiled material."""
    _h, _r, blocks = kv3_tool.parse_resource(vmat_bytes)
    for bt, bd in blocks:
        if bt == "DATA":
            _fg, _v, _cm, root = kv3_tool.decode_kv3(bd)
            r = root.value
            tex = {e.value["m_name"].value: e.value["m_pValue"].value for e in r.get("m_textureParams", kv3_tool.KVValue("array", [])).value
                   if e.vtype == "object" and "m_name" in e.value and "m_pValue" in e.value}
            ints = {e.value["m_name"].value: e.value["m_nValue"].value for e in r.get("m_intParams", kv3_tool.KVValue("array", [])).value
                    if e.vtype == "object" and "m_name" in e.value and "m_nValue" in e.value}
            return r["m_materialName"].value if "m_materialName" in r else "", tex, ints
    return "", {}, {}


def _build_dome_inside() -> bool:
    """The ult's double shell (mango_dome.py): the arena texture, the inner shell's material and the new model.

    Returns False, after a warning, when something it needs is missing or fails a check: the ult then keeps its one
    shell, drawn on both sides, as before."""
    rel = lambda path: os.path.join(BUILD_DIR, path.replace("/", os.sep) + "_c")
    glb = os.path.join(DEC_DIR, r"models/particle/aligned_sphere_fx_model.glb")
    bomb_raw = os.path.join(RAW_DIR, r"models/abilities/kelvin_fx_bomb_model.vmdl_c")
    shield_raw = os.path.join(RAW_DIR, r"models/abilities/materials/kelvin_ice_beam_shield.vmat_c")
    color_tpl = os.path.join(RAW_DIR, r"models/abilities/materials/ice_dome_color_psd_3a38e562.vtex_c")
    small_tpl = os.path.join(RAW_DIR, r"models/abilities/materials/kelvin_ice_beam_shield_trans_psd_279d3e46.vtex_c")
    missing = [os.path.relpath(f, BASE_DIR) for f in (glb, bomb_raw, shield_raw, color_tpl, small_tpl) if not os.path.exists(f)]
    if missing:
        print(f"  [WARN] ult por dentro: falta {', '.join(missing)}; a ult fica com a casca de sempre")
        return False
    outputs = [rel(mango_dome.MODEL), rel(mango_dome.INNER_MATERIAL), rel(mango_dome.INNER_COLOR),
               rel(mango_dome.INNER_GLOW_MASK), rel(mango_dome.INNER_METAL)]
    try:
        # 1. The arena of mango trees (mango_arena_art.py) in the inner shell's texture layout; alpha = opacity
        arena = mango_arena_art.canvas_to_texture(mango_arena_art.paint_arena(), 2048)
        Image.fromarray(arena, mode="RGBA").save(os.path.join(TEX_DIR, "skill4_dome_inner_arena.png"))
        for path in outputs:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        vtex_packer.pack_vtex_file(color_tpl, Image.fromarray(arena, mode="RGBA"), rel(mango_dome.INNER_COLOR), srgb=True)
        vtex_packer.pack_vtex_file(small_tpl, Image.new("RGBA", (512, 512), (255, 255, 255, 255)), rel(mango_dome.INNER_GLOW_MASK), srgb=False)
        vtex_packer.pack_vtex_file(small_tpl, Image.new("RGBA", (512, 512), (0, 0, 0, 255)), rel(mango_dome.INNER_METAL), srgb=False)

        # 2. Its material: a copy of the beam shield's (pbr, translucent, self-illuminated, one-sided) with the arena,
        # an even glow, no metal, no detail layer, no rim highlight and nothing scrolling
        sb = open(shield_raw, "rb").read()
        shield_name, tex, ints = _vmat_info(sb)
        if ints.get("F_TRANSLUCENT") != 1 or ints.get("F_SELF_ILLUM") != 1 or "g_tColor" not in tex:
            raise RuntimeError("o material do escudo da skill 3 mudou (precisa ser translucido e com brilho proprio)")
        swaps = {tex["g_tColor"]: mango_dome.INNER_COLOR, shield_name: mango_dome.INNER_MATERIAL}
        if "g_tSelfIllumMask" in tex:
            swaps[tex["g_tSelfIllumMask"]] = mango_dome.INNER_GLOW_MASK
        if "g_tMetalness" in tex:
            swaps[tex["g_tMetalness"]] = mango_dome.INNER_METAL
        zero, one = [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]
        inner = kv3_tool.edit_vmat(
            sb,
            texture_swaps=swaps,
            vector_overrides={
                "g_vColorTint1": [1.0, 1.0, 1.0, 0.0], "TextureColor1": [1.0, 1.0, 1.0, 0.0],
                "g_vSelfIllumTint1": [1.0, 1.0, 1.0, 0.0], "g_vDetailColorTint1": [1.0, 1.0, 1.0, 0.0],
                "g_vHighlightTint1": zero, "TextureMetalness1": zero,
                "g_vAlbedoScrollSpeed1": zero, "g_vNormalAndRoughnessScrollSpeed1": zero, "g_vSelfIllumScrollSpeed1": zero,
                "g_vAlbedoTexcoordScale1": one, "g_vAlbedoTexcoordOffset1": zero,
                "g_vNormalTexcoordScale1": one, "g_vNormalTexcoordOffset1": zero,
                "g_vSelfIllumTexcoordScale1": one, "g_vSelfIllumTexcoordOffset1": zero,
            },
            scalar_overrides={
                "g_flOpacityScale1": 1.0, "g_flSelfIllumScale1": mango_dome.INNER_GLOW, "g_flSelfIllumAlbedoFactor1": 1.0,
                "g_flDetailBlendFactor1": 0.0, "g_flHighlightCoverage1": 0.0, "g_flHighlightTintBrightness1": 0.0,
                "g_flAlbedoTexcoordRotation1": 0.0, "g_flNormalTexcoordRotation1": 0.0, "g_flSelfIllumTexcoordRotation1": 0.0,
            },
        )
        name, new_tex, _ints = _vmat_info(inner)
        if name != mango_dome.INNER_MATERIAL or new_tex.get("g_tColor") != mango_dome.INNER_COLOR:
            raise RuntimeError("a copia do material nao ficou com o nome e a textura novos")
        with open(rel(mango_dome.INNER_MATERIAL), "wb") as f:
            f.write(inner)

        # 3. The model: the vanilla sphere (outer shell, ice_dome.vmat) plus the inner shell turned inside out
        rep = mango_dome.write_model(bomb_raw, rel(mango_dome.MODEL), glb)
        chk_glb = os.path.join(TEX_DIR, "kelvin_mango_dome_check.glb")
        chk = subprocess.run([S2V_CLI, "-i", rel(mango_dome.MODEL), "-o", chk_glb, "--gltf_export_format", "glb"],
                             capture_output=True, text=True)
        if chk.returncode != 0 or len(preview_3d.load_glb(chk_glb)) != 2:
            raise RuntimeError(f"o modelo novo nao passou no Source2Viewer: {chk.stderr[-400:]}")
        print(f"  ult por dentro: arena de mangueiras na casca de dentro ({rep['inner_triangles']} triangulos) + casca "
              f"de fora de sempre ({rep['outer_triangles']} triangulos, raio {rep['radius']:.1f}) ... OK!")
        return True
    except Exception as e:  # keep the ult as it was rather than half a double shell
        for path in outputs:
            if os.path.exists(path):
                os.remove(path)
        print(f"  [WARN] ult por dentro nao montada ({e}); a ult fica com a casca de sempre")
        return False


def _golden_ring(alpha: np.ndarray) -> np.ndarray:
    """The ult's ground ring: golden juice, a lighter yellow inside fading to orange at the rim, on the vanilla ring's
    alpha (its shape). Returns RGB uint8."""
    h, w = alpha.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx + 0.5) / w * 2 - 1, (yy + 0.5) / h * 2 - 1)
    t = np.clip((r - 0.62) / 0.38, 0, 1)
    t = t * t * (3 - 2 * t)
    rng = np.random.default_rng(12)
    noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), max(h, w) / 160.0)
    noise = (noise - noise.min()) / max(float(noise.max() - noise.min()), 1e-6)
    inner, rim = np.array([255.0, 222.0, 120.0]), np.array([250.0, 160.0, 46.0])
    rgb = (inner * (1 - t[..., None]) + rim * t[..., None]) * (0.9 + 0.2 * noise[..., None])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def build_skill_4() -> None:
    print("=== Building Skill 4: Manga Gigante (Ult) - por fora a manga, por dentro uma arena de mangueiras ===")
    dome_rgba, nrm = _bake_giant_mango_dome(2048)
    Image.fromarray(dome_rgba, mode="RGBA").save(os.path.join(TEX_DIR, "skill4_ice_dome_color.png"))

    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"models/abilities/materials/ice_dome_color_psd_3a38e562.vtex_c"),
        Image.fromarray(dome_rgba, mode="RGBA"),
        os.path.join(BUILD_DIR, r"models/abilities/materials/ice_dome_color_psd_3a38e562.vtex_c"),
        srgb=True,
    )
    vtex_packer.pack_vtex_file(
        os.path.join(RAW_DIR, r"models/abilities/materials/ice_dome_normal_psd_99c23476.vtex_c"),
        nrm,
        os.path.join(BUILD_DIR, r"models/abilities/materials/ice_dome_normal_psd_99c23476.vtex_c"),
        srgb=False,
    )

    # Inside: the double shell. When it is built the mango skin (the outer shell) draws front faces only, and the
    # particle system draws the new model with its own materials (particle_tweaks.dome_model).
    double = _build_dome_inside()
    particle_tweaks.DOME_MODEL = mango_dome.MODEL if double else None
    one_sided = {"F_RENDER_BACKFACES": 0} if double else {}
    id_b = open(os.path.join(RAW_DIR, r"models/abilities/materials/ice_dome.vmat_c"), "rb").read()
    save_raw_or_build(
        r"models/abilities/materials/ice_dome.vmat_c",
        kv3_tool.edit_vmat(
            id_b,
            vector_overrides={
                "g_vCloakColorTint1": [1.0, 0.62, 0.14, 1.0],
                "g_vColorTint1": [1.0, 1.0, 1.0, 1.0],
                "g_vSelfIllumTint1": [1.0, 0.72, 0.24, 0.0],
            },
            scalar_overrides={
                "g_flCloakIntensity1": 0.50,
                "g_flCloakFresnelEffect": 0.45,
                "g_flCloakBlurAmount1": 0.010,
                "g_flSelfIllumScale1": 0.65,
                "g_flSelfIllumAlbedoFactor1": 1.0,
            },
            int_overrides=one_sided,
            searchable_overrides={**one_sided, "renderbackfaces": 0, "AllowBackfaceCulling": 1} if double else None,
        ),
    )

    # The ground ring under the dome: golden juice in the vanilla ring's shape (it used to be a brown juice tile)
    for rel_proj, is_nrm in [
        (r"materials/particle/projected/kelvin_ice_dome_projected_psd_b5785889.vtex_c", False),
        (r"materials/particle/projected/kelvin_ice_dome_projected_psd_d86c1818.vtex_c", True),
    ]:
        png_name = os.path.basename(rel_proj).replace(".vtex_c", ".png")
        orig_a = np.asarray(Image.open(os.path.join(DEC_DIR, "materials", "particle", "projected", png_name)).convert("RGBA"))[..., 3]
        ring = _golden_ring(orig_a)
        if not is_nrm:
            out_proj = np.dstack([ring, (orig_a.astype(np.float32) * 0.85).astype(np.uint8)])
            Image.fromarray(out_proj, mode="RGBA").save(os.path.join(TEX_DIR, "skill4_ground_ring.png"))
            vtex_packer.pack_vtex_file(os.path.join(RAW_DIR, rel_proj.replace("/", os.sep)), Image.fromarray(out_proj, mode="RGBA"), os.path.join(BUILD_DIR, rel_proj.replace("/", os.sep)), srgb=True)
        else:
            n1k = np.asarray(height_to_normal_roughness(ring, roughness_val=150, strength=1.2)).copy()
            n1k[..., 3] = orig_a
            vtex_packer.pack_vtex_file(os.path.join(RAW_DIR, rel_proj.replace("/", os.sep)), Image.fromarray(n1k, mode="RGBA"), os.path.join(BUILD_DIR, rel_proj.replace("/", os.sep)), srgb=False)

    dp_b = open(os.path.join(RAW_DIR, r"materials/particle/projected/kelvin_ice_dome_projected.vmat_c"), "rb").read()
    save_raw_or_build(
        r"materials/particle/projected/kelvin_ice_dome_projected.vmat_c",
        kv3_tool.edit_vmat(dp_b, vector_overrides={"g_vColorTint": [1.0, 1.0, 1.0, 0.0]}),  # the art has its colours
    )


def _blend_palette(r: float, g: float, b: float, primary: tuple, secondary: tuple, accent: tuple) -> tuple[float, float, float]:
    r_c, g_c, b_c = max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b))
    h, s, v = colorsys.rgb_to_hsv(r_c, g_c, b_c)
    if v < 0.02:
        return (r, g, b)
    hdr = max(1.0, max(r, g, b))
    if s < 0.25:
        t_rgb = accent
        mix = 0.72
    elif h < 0.56:
        t_rgb = accent
        mix = 0.92
    elif h < 0.64:
        t_rgb = primary
        mix = 0.96
    else:
        t_rgb = secondary
        mix = 0.96
    nr = (r_c * (1.0 - mix) + t_rgb[0] * v * mix) * hdr
    ng = (g_c * (1.0 - mix) + t_rgb[1] * v * mix) * hdr
    nb = (b_c * (1.0 - mix) + t_rgb[2] * v * mix) * hdr
    return (nr, ng, nb)


def recolor_all_particles() -> None:
    print("=== Recoloring all Kelvin Particle Systems (.vpcf_c) ===")
    fn_skill1 = lambda r, g, b: _blend_palette(r, g, b, (1.0, 0.55, 0.04), (0.95, 0.36, 0.02), (1.0, 0.84, 0.18))
    fn_skill2 = lambda r, g, b: _blend_palette(r, g, b, (0.24, 0.65, 0.22), (0.46, 0.30, 0.14), (0.88, 0.78, 0.24))
    fn_skill3 = lambda r, g, b: _blend_palette(r, g, b, (0.42, 0.66, 0.18), (0.58, 0.44, 0.10), (0.74, 0.82, 0.24))
    fn_skill4 = lambda r, g, b: _blend_palette(r, g, b, (1.0, 0.52, 0.06), (0.95, 0.34, 0.04), (1.0, 0.84, 0.22))

    swaps_skill1 = {
        "materials/particle/snowflake/snowflake_color.vtex": "materials/particle/abilities/kelvin/mango_droplet_sheet.vtex",
        "materials/particle/snowflake/snowflake_normal.vtex": "materials/particle/abilities/kelvin/mango_droplet_normal.vtex",
        "materials/models/particle/sphere_hotblue2.vtex": "materials/particle/abilities/kelvin/mango_flare.vtex",
        "materials/models/statuseffects/colorwarp_frosty_effigy_dire.vtex": "materials/particle/abilities/kelvin/colorwarp_mango_juice.vtex",
    }
    swaps_foliage = {
        "materials/particle/snowflake/snowflake_color.vtex": "materials/particle/abilities/kelvin/mango_leaf_sheet.vtex",
        "materials/models/particle/sphere_hotblue2.vtex": "materials/particle/abilities/kelvin/mango_flare.vtex",
    }
    swaps_dome_mango = {
        "materials/particle/snowflake/snowflake_color.vtex": "materials/particle/abilities/kelvin/mango_droplet_sheet.vtex",
        "materials/particle/snowflake/snowflake_normal.vtex": "materials/particle/abilities/kelvin/mango_droplet_normal.vtex",
        "materials/models/particle/sphere_hotblue2.vtex": "materials/particle/abilities/kelvin/mango_flare.vtex",
    }
    swaps_beam = {
        "materials/particle/beam_energy_01.vtex": "materials/particle/abilities/kelvin/rotten_mango_beam.vtex",
        "materials/particle/beam_generic_7.vtex": "materials/particle/abilities/kelvin/rotten_mango_beam.vtex",
        "materials/particle/beam_blue_energy_01.vtex": "materials/particle/abilities/kelvin/rotten_mango_beam.vtex",
        "materials/particle/blueflare1.vtex": "materials/particle/abilities/kelvin/rotten_mango_flare.vtex",
        "materials/particle/ice/ice_bits.vtex": "materials/particle/abilities/kelvin/rotten_mango_chunks.vtex",
    }

    vpcf_files = []
    vpcf_files.extend(glob.glob(os.path.join(RAW_DIR, "particles", "abilities", "kelvin", "*.vpcf_c")))
    vpcf_files.extend(glob.glob(os.path.join(RAW_DIR, "particles", "weapon_fx", "kelvin", "*.vpcf_c")))
    st = os.path.join(RAW_DIR, "particles", "status_fx", "status_fx_kelvin_freeze.vpcf_c")
    if os.path.exists(st):
        vpcf_files.append(st)

    count = 0
    for src_p in sorted(vpcf_files):
        rel = os.path.relpath(src_p, RAW_DIR).replace("\\", "/")
        name = os.path.basename(src_p).lower()
        if "grenade" in name or "freeze" in name or "weapon_fx" in rel or "crystal_shield" in name:
            fn = fn_skill1
            swaps = swaps_skill1
        elif "ice_path" in name:
            fn = fn_skill2
            swaps = swaps_foliage
        elif "beam" in name:
            fn = fn_skill3
            swaps = swaps_beam
        elif "dome" in name:
            fn = fn_skill4
            swaps = swaps_dome_mango
        else:
            fn = fn_skill1
            swaps = swaps_skill1

        data = open(src_p, "rb").read()
        out_data = kv3_tool.recolor_vpcf(data, fn, ref_swaps=swaps)

        # Keep Giant Mango dome model crisp & bright warm orange, and enrich swirling fruit/pollen particles
        # (the drops on the shell, _frost, get their final numbers in particle_tweaks)
        if name in (
            "kelvin_ice_dome_particle_model.vpcf_c",
            "kelvin_ice_dome_particle_sparkle.vpcf_c",
            "kelvin_ice_dome_particle_edge.vpcf_c",
        ):
            hdr_ver, res_ver, blocks = kv3_tool.parse_resource(out_data)
            new_blocks = []
            for bt, bd in blocks:
                if bt == "DATA":
                    fg, _v, _cm, root = kv3_tool.decode_kv3(bd)
                    if root.vtype == "object":
                        if name == "kelvin_ice_dome_particle_model.vpcf_c":
                            # Bright warm white-gold vertex tint so the Giant Orange Mango texture & green stem aren't darkened
                            kv3_tool._recolor_kv3_recursive(root, lambda r, g, b: (min(1.0, max(r, 0.96)), min(1.0, max(g, 0.72)), min(1.0, max(b, 0.25))))
                            if "m_ConstantColor" in root.value and root.value["m_ConstantColor"].vtype == "array":
                                arr = root.value["m_ConstantColor"].value
                                for idx, val in enumerate((255, 240, 215, 255)):
                                    if idx < len(arr):
                                        arr[idx] = kv3_tool.KVValue(arr[idx].vtype, val, arr[idx].flag)
                        elif name == "kelvin_ice_dome_particle_sparkle.vpcf_c":
                            if "m_nMaxParticles" in root.value:
                                root.value["m_nMaxParticles"] = kv3_tool.KVValue(root.value["m_nMaxParticles"].vtype, 64, root.value["m_nMaxParticles"].flag)
                            for em in root.value.get("m_Emitters", kv3_tool.KVValue("array", [])).value:
                                if em.vtype == "object" and "m_flEmitRate" in em.value and em.value["m_flEmitRate"].vtype == "object":
                                    er = em.value["m_flEmitRate"].value
                                    if "m_flLiteralValue" in er:
                                        er["m_flLiteralValue"] = kv3_tool.KVValue(er["m_flLiteralValue"].vtype, 24.0, er["m_flLiteralValue"].flag)
                            # Golden-mango firefly/pollen sparkles!
                            kv3_tool._recolor_kv3_recursive(root, lambda r, g, b: (1.0, 0.82, 0.16))
                        elif name == "kelvin_ice_dome_particle_edge.vpcf_c":
                            if "m_nMaxParticles" in root.value:
                                root.value["m_nMaxParticles"] = kv3_tool.KVValue(root.value["m_nMaxParticles"].vtype, 32, root.value["m_nMaxParticles"].flag)
                            for em in root.value.get("m_Emitters", kv3_tool.KVValue("array", [])).value:
                                if em.vtype == "object" and "m_nParticlesToEmit" in em.value and em.value["m_nParticlesToEmit"].vtype == "object":
                                    pe = em.value["m_nParticlesToEmit"].value
                                    if "m_flLiteralValue" in pe:
                                        pe["m_flLiteralValue"] = kv3_tool.KVValue(pe["m_flLiteralValue"].vtype, 32.0, pe["m_flLiteralValue"].flag)
                    new_blocks.append(("DATA", kv3_tool.encode_kv3_v5(fg, root, compress=True)))
                else:
                    new_blocks.append((bt, bd))
            out_data = kv3_tool.build_resource(hdr_ver, res_ver, new_blocks)

        # Per-file edits (final values)
        save_raw_or_build(rel, particle_tweaks.apply(name, out_data))
        count += 1
    print(f"Recolored & packed {count} particle systems!")


def main() -> None:
    build_sprite_helpers()
    build_skill_1()
    build_skill_2()
    build_skill_3()
    build_skill_4()
    recolor_all_particles()


if __name__ == "__main__":
    main()
