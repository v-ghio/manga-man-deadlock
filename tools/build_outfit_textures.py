"""Paint Homem Manga (Biris): orange cape, green outfit with the friend's rotten mango tree (outfit A, "Uma mangueira
so"), mango accessories, the giant mango backpack (option M1, "manga deitada"), and the Pinocchio gun (option 3,
"Nariz de mentiroso").

The tree is drawn by mango_tree_art.py and laid onto the outfit through each texel's 3D position, so it runs across
seams as one picture: the trunk climbs one trouser leg and the branches spread over the chest and the back. The
pouches (mouldy leather with a burned-in mango), the wooden medal and little mangoes on the chest and the wicker
baskets of mangoes at the hip come from assets/outfit_paint/. The backpack texture is the rotten mango with the 7K
sticker, painted by mango_pack_paint.py; build_mango_pack.py swaps the log for the mango in the model. The gun is
painted by pinocchio_paint.py; build_pinocchio_gun.py adds the nose, twigs, leaves and mangoes to the model.
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preview_3d
import config
import mango_pack_geom
import mango_pack_paint
import mango_tree_art
import pinocchio_geom
import pinocchio_paint
from model_biris_face_v2 import rasterize_3d_uv_maps

BASE_DIR = config.BASE_DIR
DEC_DIR = config.DEC_DIR
UV_DIR = config.UV_DIR
OUT_DIR = config.TEX_DIR
os.makedirs(OUT_DIR, exist_ok=True)

# Old leafy branch fabric: no longer on the outfit, still the source of the Skill 2 branch path tile
OUTFIT_BRANCH_JPG = os.path.join(config.ASSETS_DIR, "outfit_mango_fabric.jpg")
VANILLA_GLB = os.path.join(UV_DIR, "kelvin_mats.glb")
GUN_MAT_DEC = os.path.join(DEC_DIR, "models", "heroes_staging", "kelvin", "materials")
GUN_AO_PNG = os.path.join(GUN_MAT_DEC, "kelvin_gun_ao_png_1b0469d7.png")
GUN_NORMAL_PNG = os.path.join(GUN_MAT_DEC, "kelvin_gun_normal_png_52ed88d2.png")
ART_SHADING = 0.55  # share of the vanilla fabric shading (folds, AO) that the tree takes; the fabric takes all of it
PAINT_DIR = os.path.join(config.ASSETS_DIR, "outfit_paint")  # pouches, chest medal, hip baskets (painted per texel)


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


def surface_maps(mat_substr: str, size: int = 2048):
    """Bind-pose position and normal (glTF metres) of every texel of one material's UV islands in kelvin_mats.glb,
    and which texels lie on an island (dilated by a few pixels, so the seams are painted too)."""
    prims = [p for p in preview_3d.load_glb(VANILLA_GLB) if mat_substr in p[0].lower()]
    pos, nrm, uv, tris, n = [], [], [], [], 0
    for _, p, nn, u, ind in prims:
        pos.append(p)
        nrm.append(nn)
        uv.append(u)
        tris.append(np.asarray(ind).reshape(-1, 3) + n)
        n += len(p)
    pm, nm, valid, _ = rasterize_3d_uv_maps(np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv),
                                            np.concatenate(tris), size)
    return pm, nm, valid


def tree_on(mat_substr: str, region: np.ndarray, front, back) -> np.ndarray:
    """Premultiplied RGBA (0..1) of the mango tree on each texel of `region` of one outfit texture."""
    pm, nm, valid = surface_maps(mat_substr, region.shape[0])
    art = mango_tree_art.project_tree(pm[region], nm[region], front, back)
    art[~valid[region]] = 0.0
    return art


def paint_tree_fabric(out: np.ndarray, region: np.ndarray, shade: np.ndarray, base_rgb, art: np.ndarray) -> None:
    """Green fabric with the mango tree on it, in `region`.

    `shade` is the vanilla texture's painted shading (folds, AO). The green fabric takes all of it; the tree takes
    only ART_SHADING of it, so the bark, leaves and mangoes stay readable in the folds.
    """
    s = shade[region][:, None]
    a = art[:, 3:4]
    fabric = np.asarray(base_rgb, dtype=np.float32)[None, :] * s
    tree = art[:, :3] * 255.0 * (1.0 + (s - 1.0) * ART_SHADING)
    out[region] = np.clip(tree + fabric * (1.0 - a), 0, 255)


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


def apply_outfit_paint(out: np.ndarray, alpha: np.ndarray, name: str) -> None:
    """Lay assets/outfit_paint/<name>_paint.png over the texture: the pouches, medal, little mangoes and baskets,
    already painted texel by texel for this UV layout. Where it covers, metalness (the texture's alpha) comes from
    <name>_metal.png: only the brass buckles are metal."""
    paint_p = os.path.join(PAINT_DIR, f"{name}_paint.png")
    metal_p = os.path.join(PAINT_DIR, f"{name}_metal.png")
    if not os.path.isfile(paint_p):
        print(f"[WARN] Missing {paint_p}: the {name} texture keeps the old pouches and hip pieces")
        return
    paint = np.asarray(Image.open(paint_p).convert("RGBA"))
    if paint.shape[:2] != out.shape[:2]:
        raise SystemExit(f"{paint_p} is {paint.shape[1]}x{paint.shape[0]}, the texture is {out.shape[1]}x{out.shape[0]}")
    cover = paint[..., 3] > 127
    out[cover] = paint[cover, :3]
    metal = np.asarray(Image.open(metal_p).convert("L")) > 127 if os.path.isfile(metal_p) else np.zeros_like(cover)
    alpha[cover] = np.where(metal[cover], 255, 0)


def build_upper_texture(front, back) -> Image.Image:
    rel = r"models/heroes_staging/kelvin_explorer/materials/kelvin_shape_upper_color_png_b45117d9.png"
    orig = np.asarray(Image.open(os.path.join(DEC_DIR, rel)).convert("RGBA"))
    rgb = orig[..., :3].astype(np.float32)
    alpha = orig[..., 3]  # Metalness in Alpha

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = mx - mn
    lum = (0.299 * r + 0.587 * g + 0.114 * b)

    # 1. Blue parka / fabric / trim -> warm mango-leaf green with the friend's rotten mango tree on it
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

    # Green fabric with the tree: branches over the chest and the back, a few leaves and mangoes
    art = tree_on("kelvin_explorer_upper", is_blue, front, back)
    paint_tree_fabric(out, is_blue, np.clip(lum / 128.0, 0.55, 1.35), (42.0, 118.0, 32.0), art)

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

    # Mouldy leather pouches with a burned mango, the wooden medal and the two little mangoes on the chest
    alpha = alpha.copy()
    apply_outfit_paint(out, alpha, "upper")

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_upper_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_shape_upper_color_rgb.png"))
    print("Saved upper outfit texture!")
    return Image.fromarray(final_rgba, mode="RGBA")


def build_lower_texture(front, back) -> Image.Image:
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
    # Green fabric with the tree: the trunk climbs one trouser leg, bleached white by rot in places
    art = tree_on("kelvin_explorer_lower", is_blue, front, back)
    paint_tree_fabric(out, is_blue, np.clip(lum / 128.0, 0.55, 1.35), (40.0, 114.0, 30.0), art)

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

    # Wicker baskets of mangoes on the hip and the mouldy leather pouch with the burned mango
    alpha = alpha.copy()
    apply_outfit_paint(out, alpha, "lower")

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_lower_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_shape_lower_color_rgb.png"))
    print("Saved lower outfit texture!")
    return Image.fromarray(final_rgba, mode="RGBA")


def build_backpack_texture() -> Image.Image:
    """The giant mango backpack: the rotten mango with the 7K sticker, its leaves, stalk and rope, in the layout of
    mango_pack_geom.py (the log is gone, so none of the old backpack texture is kept). Also the backpack's normal,
    AO and glow maps, plain, so the mango has no bumps, shadows or glow from the old log."""
    colour, normal, ao, glow = mango_pack_paint.build_maps()
    Image.fromarray(colour, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_color.png"))
    Image.fromarray(colour[..., :3], mode="RGB").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_color_rgb.png"))
    Image.fromarray(normal, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_normal.png"))
    Image.fromarray(ao, mode="L").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_ao.png"))
    Image.fromarray(glow, mode="L").save(os.path.join(OUT_DIR, "kelvin_shape_backpack_selfillum.png"))
    print("Saved backpack texture (giant rotten mango)!")
    return Image.fromarray(colour, mode="RGBA")


def build_gun_texture() -> Image.Image:
    """Pinocchio gun: light varnished wood with a carved puppet face, and the nose / twig / leaf / mango patches."""
    rel = r"models/heroes_staging/kelvin/materials/kelvin_gun_color_png_1e492957.png"
    orig = np.asarray(Image.open(os.path.join(DEC_DIR, rel)).convert("RGBA"))
    if orig.shape[:2] != (pinocchio_geom.TEX_SIZE, pinocchio_geom.TEX_SIZE):
        raise SystemExit(f"Unexpected gun texture size {orig.shape[1]}x{orig.shape[0]}: the Pinocchio patches need 2048x2048")
    rgb = orig[..., :3].astype(np.float32)
    alpha = orig[..., 3]

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = (0.299 * r + 0.587 * g + 0.114 * b)
    is_blue = (b > r + 10) & (b > 75)
    is_tan = (~is_blue) & (r > b + 15) & (lum > 90)

    out = rgb.copy()
    # Tan panels -> vibrant deep mango-orange accents!
    t_lum = np.clip(lum / 145.0, 0.55, 1.3)
    out[is_tan] = np.clip(np.stack([252.0 * t_lum, 108.0 * t_lum, 16.0 * t_lum], axis=-1)[is_tan], 0, 255)

    # Blue casing -> light varnished wood with the puppet face; patches for the new nose, twigs, leaves and mangoes
    gun = pinocchio_geom.load_gun_glb(VANILLA_GLB)
    pm, nm, valid, _ = rasterize_3d_uv_maps(gun["pos"].astype(np.float32), gun["nrm"].astype(np.float32), gun["uv"],
                                            gun["tris"], orig.shape[0])
    out, alpha = pinocchio_paint.paint_gun(out, lum, alpha, is_blue, gun, pm, nm, valid)

    final_rgb = np.clip(out, 0, 255).astype(np.uint8)
    final_rgba = np.dstack([final_rgb, alpha])
    Image.fromarray(final_rgba, mode="RGBA").save(os.path.join(OUT_DIR, "kelvin_gun_color.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_gun_color_rgb.png"))
    print("Saved gun texture!")
    build_gun_material_maps(is_blue)
    return Image.fromarray(final_rgba, mode="RGBA")


def build_gun_material_maps(casing: np.ndarray) -> None:
    """Plain AO and flat normals under the new pieces' texture patches. The nose's patch was the inside of the
    barrel, so with the vanilla maps the nose would look dark and ridged."""
    maps = []
    for path in (GUN_AO_PNG, GUN_NORMAL_PNG):
        if os.path.isfile(path):
            maps.append(np.asarray(Image.open(path).convert("RGBA")))
        else:
            print("[WARN] Missing", path, "- run build_all.py (it extracts it); the nose keeps the vanilla shading")
            maps.append(None)
    ao, nrm = pinocchio_paint.neutral_material_maps(*maps, casing)
    for img, name in ((ao, "kelvin_gun_ao.png"), (nrm, "kelvin_gun_normal.png")):
        if img is not None:
            Image.fromarray(img, mode="RGBA").save(os.path.join(OUT_DIR, name))
            print("Saved", name)


def pinocchio_preview_prims():
    """The vanilla gun and the new pieces as preview primitives (bind pose), plus the gun's frame."""
    gun = pinocchio_geom.load_gun_glb(VANILLA_GLB)
    parts = pinocchio_geom.build_parts(gun, 0)
    nose = ("kelvin_gun", parts["pos"].astype(np.float32), parts["nrm"].astype(np.float32),
            parts["uv"].astype(np.float32), parts["tris"])
    body = ("kelvin_gun", gun["pos"].astype(np.float32), gun["nrm"].astype(np.float32), gun["uv"], gun["tris"])
    return body, nose, parts["origin"], parts["rot"]


def render_gun_sheet(gun_tex: np.ndarray, out_path: str) -> None:
    """Close-ups of the Pinocchio gun: both sides and a 3/4 view."""
    body, nose, origin, rot = pinocchio_preview_prims()
    prims = [(n, ((p - origin) @ rot.T).astype(np.float32), (nn @ rot.T).astype(np.float32), u, t)
             for n, p, nn, u, t in (body, nose)]
    tex = {"kelvin_gun": gun_tex}
    views = [preview_3d.render_view(prims, tex, yaw, pitch, 1200, 560, target=[-0.12, -0.04, 0.0], scale_mul=2.0)
             for yaw, pitch in ((0, 0), (180, 0), (30, -14))]
    face = preview_3d.render_view(prims, tex, 0, 0, 1200, 560, target=[-0.12, 0.0, 0.0], scale_mul=4.0)
    sheet = Image.new("RGB", (2400, 1120))
    for i, im in enumerate([views[0], face, views[1], views[2]]):
        sheet.paste(im, ((i % 2) * 1200, (i // 2) * 560))
    sheet.save(out_path)
    print("Saved gun preview:", out_path)


def render_mango_sheet(texs: dict, extra_prims: list, out_path: str) -> None:
    """The giant mango backpack from behind, from the side and from the front, with the pouches and hip baskets."""
    prims = [p for p in preview_3d.load_glb(VANILLA_GLB) if "kelvin_explorer_backpack" not in p[0].lower()]
    prims += list(extra_prims)
    views = [((180, 8), (0.0, 1.8, -0.2), 1.75), ((145, 10), (0.05, 1.85, -0.2), 1.55), ((0, 6), (0.0, 1.55, 0.0), 1.3)]
    ims = [preview_3d.render_view(prims, texs, yaw, pitch, 800, 800, target=list(tgt), scale_mul=sc)
           for (yaw, pitch), tgt, sc in views]
    sheet = Image.new("RGB", (2400, 800))
    for i, im in enumerate(ims):
        sheet.paste(im, (i * 800, 0))
    sheet.save(out_path)
    print("Saved mango backpack preview:", out_path)


def main() -> None:
    # Skill 2 (build_abilities.py) still paves its path with the branch fabric tile
    raw_br = np.asarray(Image.open(OUTFIT_BRANCH_JPG).convert("RGB"))
    branch_tile = make_seamless_tile(raw_br, 2048)
    Image.fromarray(branch_tile).save(os.path.join(OUT_DIR, "tile_mango_branches_2048.png"))

    print("Drawing the mango tree (outfit A)...")
    front, back = mango_tree_art.draw_outfit_tree("front"), mango_tree_art.draw_outfit_tree("back")
    build_upper_texture(front, back)
    build_lower_texture(front, back)
    build_backpack_texture()
    build_gun_texture()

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
    _, nose, _, _ = pinocchio_preview_prims()
    mango = mango_pack_geom.preview_prim("kelvin_explorer_backpack")
    preview_3d.render_kelvin_sheet(texs, os.path.join(BASE_DIR, "work", "previews", "kelvin_biris_3d.png"),
                                   extra_prims=[nose, mango], drop_materials=("kelvin_explorer_backpack",))
    render_gun_sheet(texs["kelvin_gun"], os.path.join(BASE_DIR, "work", "previews", "pinocchio_gun_3d.png"))
    render_mango_sheet(texs, [nose, mango], os.path.join(BASE_DIR, "work", "previews", "mango_pack_3d.png"))


if __name__ == "__main__":
    main()
