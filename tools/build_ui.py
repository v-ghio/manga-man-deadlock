"""Build Homem Manga (Biris) hero portraits and 4 mango HUD ability icons into build/."""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vtex_packer
import build_ability_icons

BASE_DIR = r"e:\Scripts e Ferramentas\Manga-man"
RAW_DIR = os.path.join(BASE_DIR, "extracted", "raw")
DEC_DIR = os.path.join(BASE_DIR, "extracted", "decompiled")
TEX_DIR = os.path.join(BASE_DIR, "work", "textures")
BUILD_DIR = os.path.join(BASE_DIR, "build")

PORTRAIT_MAIN = r"C:\Users\Usuario\.gemini\antigravity\brain\851266f1-acff-4140-8b49-02f22c32c7d6\mango_bigfoot_deadlock_v2_1797358486973.jpg"
PORTRAIT_ALT = r"C:\Users\Usuario\.gemini\antigravity\brain\851266f1-acff-4140-8b49-02f22c32c7d6\manga_man_deadlock_portrait_v2_1797357526743.jpg"


def key_white_background(path: str) -> Image.Image:
    """Cleanly key out pure white background using flood-fill from image borders + soft edge feathering."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    h, w = rgb.shape[:2]
    # Flood-fill white background from top/left/right border pixels so internal bright eyes/highlights stay opaque!
    is_near_white = ((rgb[..., 0] > 235) & (rgb[..., 1] > 235) & (rgb[..., 2] > 235)).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    mask = is_near_white.copy()
    for x in range(0, w, 4):
        if mask[0, x] == 1:
            cv2.floodFill(mask, ff, (x, 0), 2)
        if mask[h - 1, x] == 1:
            cv2.floodFill(mask, ff, (x, h - 1), 2)
    for y in range(0, h, 4):
        if mask[y, 0] == 1:
            cv2.floodFill(mask, ff, (0, y), 2)
        if mask[y, w - 1] == 1:
            cv2.floodFill(mask, ff, (w - 1, y), 2)

    bg = (mask == 2).astype(np.float32)
    # Anti-alias border slightly
    alpha = 1.0 - cv2.GaussianBlur(bg, (5, 5), 1.0)
    alpha = np.clip((alpha - 0.12) / 0.78, 0.0, 1.0)
    rgba = np.dstack([rgb, (alpha * 255.0).astype(np.uint8)])
    return Image.fromarray(rgba, mode="RGBA")


def fit_portrait_card(fg: Image.Image, target_size: tuple[int, int], zoom_head: bool = False,
                      outline: bool = False, fill_bg: tuple | None = None) -> Image.Image:
    tw, th = target_size
    if zoom_head:
        # Tighter crop on head & upper orange collar for minimap / sm icons
        w, h = fg.size
        fg = fg.crop((int(w * 0.06), int(h * 0.05), int(w * 0.96), int(h * 0.76)))

    # Scale to fit height/width cleanly anchored at bottom
    scale = min(tw / fg.width, th / fg.height) if not zoom_head else max(tw / fg.width, th / fg.height) * 0.98
    nw, nh = max(1, int(round(fg.width * scale))), max(1, int(round(fg.height * scale)))
    rs = fg.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (tw, th), fill_bg if fill_bg else (0, 0, 0, 0))
    ox = (tw - nw) // 2
    oy = th - nh if not zoom_head else max(0, (th - nh) // 2)
    canvas.alpha_composite(rs, (ox, oy))

    if outline:
        arr = np.asarray(canvas)
        a = arr[..., 3]
        rad = max(3, tw // 28)
        dil = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1)))
        stroke = Image.fromarray(np.dstack([np.zeros((th, tw, 3), dtype=np.uint8), dil]), mode="RGBA")
        stroke.alpha_composite(canvas)
        canvas = stroke
    return canvas


def draw_ability_icons() -> dict[str, Image.Image]:
    """Create 4 crisp 137x137 white-on-transparent Deadlock HUD ability icons (8x supersampled)."""
    return build_ability_icons.draw_ability_icons()


def main() -> None:
    fg_main = key_white_background(PORTRAIT_MAIN)
    fg_alt = key_white_background(PORTRAIT_ALT)
    fg_main.save(os.path.join(TEX_DIR, "ui_biris_bigfoot_cutout.png"))
    fg_alt.save(os.path.join(TEX_DIR, "ui_biris_hero_cutout.png"))

    portrait_jobs = [
        ("kelvin_card_psd.vtex_c", fit_portrait_card(fg_main, (280, 380), zoom_head=False)),
        ("kelvin_card_gloat_psd.vtex_c", fit_portrait_card(fg_alt, (280, 380), zoom_head=False)),
        ("kelvin_card_critical_psd.vtex_c", fit_portrait_card(fg_main, (280, 380), zoom_head=False)),
        ("kelvin_sm_psd.vtex_c", fit_portrait_card(fg_main, (128, 128), zoom_head=True, outline=True)),
        ("kelvin_sm_psd_df3ec331.vtex_c", fit_portrait_card(fg_main, (128, 128), zoom_head=True, outline=True)),
        ("kelvin_mm_psd.vtex_c", fit_portrait_card(fg_main, (50, 50), zoom_head=True, outline=True)),
        ("kelvin_vertical_psd.vtex_c", fit_portrait_card(fg_main, (120, 200), zoom_head=True, fill_bg=(255, 138, 30, 255))),
    ]
    for fn, img in portrait_jobs:
        tpl = os.path.join(RAW_DIR, "panorama", "images", "heroes", fn)
        out = os.path.join(BUILD_DIR, "panorama", "images", "heroes", fn)
        vtex_packer.pack_vtex_file(tpl, img, out, srgb=True)
        img.save(os.path.join(TEX_DIR, "ui_" + fn.replace(".vtex_c", ".png")))
        print("Packed portrait:", fn)

    icons = draw_ability_icons()
    for fn, img in icons.items():
        tpl = os.path.join(RAW_DIR, "panorama", "images", "hud", "abilities", "kelvin", fn)
        out = os.path.join(BUILD_DIR, "panorama", "images", "hud", "abilities", "kelvin", fn)
        vtex_packer.pack_vtex_file(tpl, img, out, srgb=True)
        img.save(os.path.join(TEX_DIR, "ui_" + fn.replace(".vtex_c", ".png")))
        print("Packed ability icon:", fn)
    preview_path = os.path.join(BASE_DIR, "work", "previews", "hud_ability_icons_preview.png")
    build_ability_icons.render_hud_preview(icons, preview_path)
    print("Saved HUD ability icons preview:", preview_path)


if __name__ == "__main__":
    main()
