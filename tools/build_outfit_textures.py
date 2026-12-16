"""Paint Homem Manga (Biris) orange cape, green tree/leaf outfit, mango accessories, backpack, and gun."""

import os
import sys
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preview_3d
import config

BASE_DIR = config.BASE_DIR
DEC_DIR = config.DEC_DIR
UV_DIR = config.UV_DIR
OUT_DIR = config.TEX_DIR
os.makedirs(OUT_DIR, exist_ok=True)

OUTFIT_BRANCH_JPG = os.path.join(config.ASSETS_DIR, "outfit_mango_fabric.jpg")


def make_seamless_tile(img_rgb: np.ndarray, size: int = 2048) -> np.ndarray:
    """Create a seamlessly tileable texture via offset + crossfade blending."""
    im = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    half = size // 2
    shifted = np.roll(np.roll(im, half, axis=0), half, axis=1)
    # Diamond weight mask: 1 at center, 0 at borders
    y = np.abs(np.linspace(-1.0, 1.0, size, dtype=np.float32))[:, None]
    x = np.abs(np.linspace(-1.0, 1.0, size, dtype=np.float32))[None, :]
    w = np.clip(1.0 - np.maximum(x, y), 0.0, 1.0)
    w = np.power(w, 0.75)[..., None]
    # Also compute weight for shifted (at corners -> center in shifted)
    # Blend where original edges meet shifted center cleanly
    edge = np.clip((np.maximum(x, y) - 0.72) / 0.28, 0.0, 1.0)[..., None]
    blended = im * (1.0 - edge) + shifted * edge
    return np.clip(blended, 0, 255).astype(np.uint8)


def rasterize_3d_mask(mat_substr: str, pred_fn, size: int = 2048) -> np.ndarray:
    """Rasterize a UV boolean mask for triangles whose vertices satisfy pred_fn(pos_mean)."""
    prims = [p for p in preview_3d.load_glb(os.path.join(UV_DIR, "kelvin_mats.glb")) if mat_substr in p[0].lower()]
    mask = np.zeros((size, size), dtype=np.uint8)
    for _, pos, _, uv, inds in prims:
        for tri in inds:
            p_mean = pos[tri].mean(axis=0)
            if pred_fn(p_mean):
                pts = np.round(uv[tri] * (size - 1)).astype(np.int32)
                cv2.fillConvexPoly(mask, pts, 255)
    # Dilate slightly so UV mip seams are covered cleanly
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
    return mask > 0


def paint_mango_gradient(uv_mask: np.ndarray, out_arr: np.ndarray, size: int = 2048) -> None:
    """Paint a glossy ripe red-orange-golden mango gradient onto masked UV islands."""
    yy, xx = np.mgrid[0:size, 0:size]
    # Vertical-ish gradient across UV: sunny yellow bottom -> vibrant mango orange -> rich mango coral-red top
    t = np.clip((yy % 512) / 512.0, 0.0, 1.0)
    r = 248.0 - 15.0 * (1.0 - t)
    g = 85.0 + 135.0 * t
    b = 18.0 + 18.0 * t
    mango = np.stack([r, g, b], axis=-1)
    # Subtle green stem dot near top of each 512 band
    out_arr[uv_mask] = np.clip(mango[uv_mask], 0, 255)


def build_upper_texture(branch_tile: np.ndarray) -> Image.Image:
    rel = r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_upper_color_png_b45117d9.png"
    orig = np.asarray(Image.open(os.path.join(DEC_DIR, rel)).convert("RGBA"))
    rgb = orig[..., :3].astype(np.float32)
    alpha = orig[..., 3]  # Metalness in Alpha

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = mx - mn
    lum = (0.299 * r + 0.587 * g + 0.114 * b)

    # 1. Blue parka / fabric / trim -> Lush warm tropical mango-tree green + elongated mango leaf pattern!
    is_blue = (b > r + 10) & (b > 75)
    # 2. White/grey fur mantle & cape & fur cuffs (down to shaded lum > 40, excluding metal/brown leather) -> Deep Mango-Orange Cape!
    is_brown_base = (r > b + 24) & (lum < 115)
    is_fur_cape = (~is_blue) & (sat < 42) & (lum > 35) & (alpha < 80) & (~is_brown_base)
    # 3. Chest medallion / flasks on upper (3D front chest blue disc or small pendants) -> ripe mango gold!
    medallion_mask = rasterize_3d_mask(
        "kelvin_explorer_upper",
        lambda p: (p[1] > 1.78) and (p[1] < 2.02) and (p[2] > 0.16) and (-0.28 < p[0] < 0.05),
    )

    out = rgb.copy()

    # Paint lush warm tropical green fabric with authentic mango branch/leaf/fruit texture
    b_tile = branch_tile.astype(np.float32)
    b_2x = np.tile(cv2.resize(b_tile, (1024, 1024)), (2, 2, 1))
    green_shade = np.clip(lum / 128.0, 0.55, 1.35)[..., None]
    base_green = np.stack([42.0 * np.ones_like(r), 118.0 * np.ones_like(r), 32.0 * np.ones_like(r)], axis=-1) * green_shade
    leaf_mix = base_green * 0.45 + (b_2x * green_shade) * 0.55
    out[is_blue] = np.clip(leaf_mix[is_blue], 0, 255)

    # Paint vibrant deep mango-orange fur cape (100% orange even in shadowed undersides!)
    fur_lum = np.clip(lum / 170.0, 0.38, 1.25)
    cape_r = 255.0 * np.power(fur_lum, 0.72)
    cape_g = 90.0 * np.power(fur_lum, 1.15)
    cape_b = 10.0 * np.power(fur_lum, 1.35)
    cape_rgb = np.stack([cape_r, cape_g, cape_b], axis=-1)
    out[is_fur_cape] = np.clip(cape_rgb[is_fur_cape], 0, 255)

    # Enrich brown leather straps/pouches with warm mango-wood leather
    is_brown = (~is_blue) & (~is_fur_cape) & (r > b + 12) & (lum < 170)
    wood_lum = np.clip(lum / 110.0, 0.5, 1.35)
    out[is_brown] = np.clip(np.stack([128.0 * wood_lum, 76.0 * wood_lum, 38.0 * wood_lum], axis=-1)[is_brown], 0, 255)

    # Paint chest medallion/charms ripe mango orange-gold!
    paint_mango_gradient(medallion_mask & is_blue, out)

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_upper_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_shape_upper_color_rgb.png"))
    print("Saved upper outfit texture!")
    return Image.fromarray(final_rgba, mode="RGBA")


def build_lower_texture(branch_tile: np.ndarray) -> Image.Image:
    rel = r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_lower_color_png_10a75f59.png"
    orig = np.asarray(Image.open(os.path.join(DEC_DIR, rel)).convert("RGBA"))
    rgb = orig[..., :3].astype(np.float32)
    alpha = orig[..., 3]

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = mx - mn
    lum = (0.299 * r + 0.587 * g + 0.114 * b)

    is_blue = (b > r + 10) & (b > 70)

    # Detect ONLY the 2 grey hip flasks hanging on back-left hip (+X in model space = viewer-left in Back view!)
    flask_mask = rasterize_3d_mask(
        "kelvin_explorer_lower",
        lambda p: (p[1] > 0.92) and (p[1] < 1.24) and (p[2] < -0.24) and (p[0] > 0.16),
    ) & (sat < 32)
    # Detect lower boots / Bigfoot feet (y < 0.30) for shaggy chestnut Bigfoot fur + mango splatters!
    boot_feet_mask = rasterize_3d_mask(
        "kelvin_explorer_lower",
        lambda p: (p[1] < 0.30),
    )
    is_brown_base = (r > b + 24) & (lum < 115)
    is_fur = (~is_blue) & (sat < 42) & (lum > 40) & (alpha < 80) & (~is_brown_base) & (~boot_feet_mask) & (~flask_mask)
    is_metal_trim = (~is_blue) & (sat < 42) & (alpha >= 80) & (~boot_feet_mask) & (~flask_mask)

    out = rgb.copy()
    b_2x = np.tile(cv2.resize(branch_tile.astype(np.float32), (1024, 1024)), (2, 2, 1))
    green_shade = np.clip(lum / 128.0, 0.55, 1.35)[..., None]
    base_green = np.stack([40.0 * np.ones_like(r), 114.0 * np.ones_like(r), 30.0 * np.ones_like(r)], axis=-1) * green_shade
    leaf_mix = base_green * 0.45 + (b_2x * green_shade) * 0.55
    out[is_blue] = np.clip(leaf_mix[is_blue], 0, 255)

    # Fur cape tail & boot fur cuffs -> vibrant deep mango-orange!
    fur_lum = np.clip(lum / 170.0, 0.38, 1.25)
    cape_rgb = np.stack([255.0 * np.power(fur_lum, 0.72), 90.0 * np.power(fur_lum, 1.15), 10.0 * np.power(fur_lum, 1.35)], axis=-1)
    out[is_fur] = np.clip(cape_rgb[is_fur], 0, 255)

    # Metallic shin wraps / boot trim (previously white with alpha >= 80) -> warm burnished bronze-gold!
    metal_lum = np.clip(lum / 165.0, 0.45, 1.20)
    bronze_trim = np.stack([168.0 * metal_lum, 108.0 * metal_lum, 42.0 * metal_lum], axis=-1)
    out[is_metal_trim] = np.clip(bronze_trim[is_metal_trim], 0, 255)

    # Bigfoot shaggy feet ("Pé Grande da Manga"): chestnut Bigfoot fur on lower boots with golden mango juice splatters!
    bf_lum = np.clip(lum / 135.0, 0.45, 1.25)
    bigfoot_fur = np.stack([104.0 * bf_lum, 66.0 * bf_lum, 38.0 * bf_lum], axis=-1)
    bf_region = boot_feet_mask & (~is_blue)
    out[bf_region] = np.clip(bigfoot_fur[bf_region], 0, 255)
    # Add mango juice splatter patches on Bigfoot feet
    yy, xx = np.mgrid[0:2048, 0:2048]
    splat = (((np.sin(xx * 0.045) * np.cos(yy * 0.045)) + 0.5 * np.sin((xx + yy) * 0.025)) > 0.72) & bf_region
    out[splat] = [245.0, 148.0, 22.0]

    # Brown leather boots/belts/pouches -> rich bark-brown
    is_brown = (~is_blue) & (~is_fur) & (~bf_region) & (r > b + 8)
    wood_lum = np.clip(lum / 115.0, 0.5, 1.35)
    out[is_brown] = np.clip(np.stack([122.0 * wood_lum, 72.0 * wood_lum, 36.0 * wood_lum], axis=-1)[is_brown], 0, 255)

    # Paint the 2 hanging hip flasks as ripe golden-orange-red mangoes with green stem tint at top!
    paint_mango_gradient(flask_mask, out)

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_lower_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_shape_lower_color_rgb.png"))
    print("Saved lower outfit texture!")
    return Image.fromarray(final_rgba, mode="RGBA")


def build_backpack_texture(branch_tile: np.ndarray) -> Image.Image:
    rel = r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_backpack_color_png_f81eab2e.png"
    orig = np.asarray(Image.open(os.path.join(DEC_DIR, rel)).convert("RGBA"))
    rgb = orig[..., :3].astype(np.float32)
    alpha = orig[..., 3]

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    sat = rgb.max(axis=-1) - rgb.min(axis=-1)
    lum = (0.299 * r + 0.587 * g + 0.114 * b)
    is_blue_core = (b > r + 6) & (b > 72)
    is_pod_shell = (~is_blue_core) & (sat < 45) & (lum > 35)
    is_harness = (~is_blue_core) & (~is_pod_shell)

    out = rgb.copy()
    # Two shoulder pod housings -> Ripe vibrant mango-orange-red fruit shells with warm coral blush & subtle gold speckles!
    shell_lum = np.clip(lum / 120.0, 0.45, 1.35)
    yy, xx = np.mgrid[0:2048, 0:2048]
    blush = 0.5 + 0.5 * np.sin(xx * 0.004 + yy * 0.003)
    pod_r = 252.0 * np.power(shell_lum, 0.72)
    pod_g = (118.0 - 42.0 * blush) * shell_lum
    pod_b = (14.0 + 10.0 * blush) * shell_lum
    out[is_pod_shell] = np.clip(np.stack([pod_r, pod_g, pod_b], axis=-1)[is_pod_shell], 0, 255)
    # Subtle golden lenticel speckles on the giant mango backpack pods
    dots = (((np.sin(xx * 0.055) * np.cos(yy * 0.055)) + 0.45 * np.cos((xx - yy) * 0.032)) > 1.24) & is_pod_shell
    out[dots] = [255.0, 214.0, 86.0]

    # Harness straps & metal buckles -> rich warm mahogany-bark leather
    wood_lum = np.clip(lum / 105.0, 0.45, 1.35)
    out[is_harness] = np.clip(np.stack([115.0 * wood_lum, 64.0 * wood_lum, 28.0 * wood_lum], axis=-1)[is_harness], 0, 255)

    # Center cryo core -> Pressurized Glowing Golden-Orange Mango Juice Tank!
    core_lum = np.clip(lum / 115.0, 0.55, 1.45)
    mango_core = np.stack([255.0 * np.power(core_lum, 0.68), 120.0 * core_lum, 14.0 * core_lum], axis=-1)
    out[is_blue_core] = np.clip(mango_core[is_blue_core], 0, 255)

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_color_rgb.png"))
    print("Saved backpack texture!")
    return Image.fromarray(final_rgba, mode="RGBA")


def build_gun_texture(branch_tile: np.ndarray) -> Image.Image:
    rel = r"models/heroes_staging/kelvin/materials/kelvin_gun_color_png_1e492957.png"
    orig = np.asarray(Image.open(os.path.join(DEC_DIR, rel)).convert("RGBA"))
    rgb = orig[..., :3].astype(np.float32)
    alpha = orig[..., 3]

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = (0.299 * r + 0.587 * g + 0.114 * b)
    is_blue = (b > r + 10) & (b > 75)
    is_tan = (~is_blue) & (r > b + 15) & (lum > 90)

    out = rgb.copy()
    b_2x = np.tile(cv2.resize(branch_tile.astype(np.float32), (1024, 1024)), (2, 2, 1))
    shade = np.clip(lum / 120.0, 0.5, 1.35)[..., None]

    # Blue gun casing -> lush warm mango-tree green with clean branch/leaf pattern
    green_gun = np.stack([42.0 * np.ones_like(r), 118.0 * np.ones_like(r), 34.0 * np.ones_like(r)], axis=-1) * shade
    out[is_blue] = np.clip((green_gun * 0.50 + b_2x * shade * 0.50)[is_blue], 0, 255)
    # Tan panels -> vibrant deep mango-orange accents!
    t_lum = np.clip(lum / 145.0, 0.55, 1.3)
    out[is_tan] = np.clip(np.stack([252.0 * t_lum, 108.0 * t_lum, 16.0 * t_lum], axis=-1)[is_tan], 0, 255)

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_gun_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_gun_color_rgb.png"))
    print("Saved gun texture!")
    return Image.fromarray(final_rgba, mode="RGBA")


def main() -> None:
    raw_br = np.asarray(Image.open(OUTFIT_BRANCH_JPG).convert("RGB"))
    branch_tile = make_seamless_tile(raw_br, 2048)
    Image.fromarray(branch_tile).save(os.path.join(OUT_DIR, "tile_mango_branches_2048.png"))

    build_upper_texture(branch_tile)
    build_lower_texture(branch_tile)
    build_backpack_texture(branch_tile)
    build_gun_texture(branch_tile)

    head_path = os.path.join(OUT_DIR, "kelvin_1001_color_biris_rgb.png")
    if not os.path.isfile(head_path):
        head_path = os.path.join(DEC_DIR, r"models\heroes_staging\kelvin\materials\kelvin_1001_color_png_1af20abd.png")
    eye_path = os.path.join(OUT_DIR, "kelvin_1004_color_hazel.png")
    if not os.path.isfile(eye_path):
        eye_path = os.path.join(DEC_DIR, r"models\heroes_staging\kelvin\materials\kelvin_1004_color_png_8e0b48e5.png")

    texs = {
        "kelvin_explorer_head": np.asarray(Image.open(head_path).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_eye": np.asarray(Image.open(eye_path).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_upper": np.asarray(Image.open(os.path.join(OUT_DIR, "kelvin_shape_upper_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_lower": np.asarray(Image.open(os.path.join(OUT_DIR, "kelvin_shape_lower_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_explorer_backpack": np.asarray(Image.open(os.path.join(OUT_DIR, "kelvin_shape_backpack_color_rgb.png")).convert("RGB"), dtype=np.float32),
        "kelvin_gun": np.asarray(Image.open(os.path.join(OUT_DIR, "kelvin_gun_color_rgb.png")).convert("RGB"), dtype=np.float32),
    }
    os.makedirs(os.path.join(BASE_DIR, "work", "previews"), exist_ok=True)
    preview_3d.render_kelvin_sheet(texs, os.path.join(BASE_DIR, "work", "previews", "kelvin_biris_3d.png"))


if __name__ == "__main__":
    main()
