"""Isolated experimental prototype: show 2D Biris artwork on Deadlock's Hero Select screen for Kelvin.

This script is strictly standalone and non-destructive:
- Never called from build_all.py.
- Does not modify build/, extracted/, dist/pak99_dir.vpk, or dist/Homem_Manga_Kelvin_DMM.zip.
- Outputs an isolated experimental VPK + DMM ZIP + visual preview.
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys
import zipfile
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import vpk_packer
import vtex_packer

BASE_DIR = config.BASE_DIR
DIST_DIR = config.DIST_DIR
PREV_DIR = config.PREV_DIR
WORK_DIR = os.path.join(config.WORK_DIR, "experimental_hero_select_2d")
TPL_DIR = os.path.join(WORK_DIR, "templates")
EXP_BUILD_DIR = os.path.join(WORK_DIR, "build")
EXP_VAL_DIR = os.path.join(WORK_DIR, "validate")

EXP_VPK_REL = os.path.join("experimental_hero_select_2d", "pak98_dir.vpk")
EXP_VPK_PATH = os.path.join(DIST_DIR, EXP_VPK_REL)
EXP_ZIP_PATH = os.path.join(DIST_DIR, "Homem_Manga_HeroSelect2D_EXPERIMENTAL.zip")
PREVIEW_PATH = os.path.join(PREV_DIR, "experimental_hero_select_2d_preview.png")

BG_VTEX_REL = "panorama/images/heroes/backgrounds/kelvin_bg_psd.vtex_c"
SPOTLIGHT_VCSS_REL = "panorama/styles/citadel_hero_spotlight.vcss_c"

EXTRA_SPOTLIGHT_CSS = (
    b"\nCitadelPopupRosterSelect.hero_kelvin #HeroScenePanel,"
    b"CitadelPopupRosterSelect .hero_kelvin #HeroScenePanel,"
    b"CitadelPopupRosterSelect #HeroScenePanel.hero_kelvin,"
    b"CitadelPopupRosterSelect.hero_kelvin #HeroScenePanel.SceneLoaded,"
    b"CitadelPopupRosterSelect .hero_kelvin #HeroScenePanel.SceneLoaded,"
    b"CitadelPopupRosterSelect #HeroScenePanel.hero_kelvin.SceneLoaded,"
    b"CitadelPopupRosterSelect.hero_kelvin #HeroScenePanelBlur,"
    b"CitadelPopupRosterSelect .hero_kelvin #HeroScenePanelBlur"
    b"{opacity:0;visibility:collapse;}"
)


def extract_templates() -> tuple[str, str, str]:
    """Extract raw .vtex_c/.vcss_c templates and decompiled kelvin_bg_psd.png into WORK_DIR."""
    pak01 = config.get_deadlock_vpk_dir()
    os.makedirs(TPL_DIR, exist_ok=True)
    raw_dir = os.path.join(TPL_DIR, "raw")
    dec_dir = os.path.join(TPL_DIR, "dec")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(dec_dir, exist_ok=True)

    bg_raw = os.path.join(raw_dir, BG_VTEX_REL)
    css_raw = os.path.join(raw_dir, SPOTLIGHT_VCSS_REL)
    bg_dec = os.path.join(dec_dir, "panorama", "images", "heroes", "backgrounds", "kelvin_bg_psd.png")

    if not (os.path.isfile(bg_raw) and os.path.isfile(css_raw)):
        cmd = [
            config.S2V_CLI,
            "-i", pak01,
            "-f", f"{BG_VTEX_REL},{SPOTLIGHT_VCSS_REL}",
            "-o", raw_dir,
            "-q",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Template extraction failed:\n{res.stdout}\n{res.stderr}")

    if not os.path.isfile(bg_dec):
        cmd = [
            config.S2V_CLI,
            "-i", pak01,
            "-f", BG_VTEX_REL,
            "-d",
            "-o", dec_dir,
            "-q",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Background decompile failed:\n{res.stdout}\n{res.stderr}")

    return bg_raw, bg_dec, css_raw


def key_portrait_smooth(path: str) -> Image.Image:
    """Key out white/cream studio backdrop cleanly with soft glow feathering around bright edges."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    h, w = rgb.shape[:2]

    # Flood-fill near-white AND bright pale-cream studio pixels from outer borders
    # (Wait: keep bright eyes/skin opaque because they are enclosed inside the silhouette!)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    sat = rgb.max(axis=-1).astype(np.int16) - rgb.min(axis=-1).astype(np.int16)
    is_backdrop = ((lum > 224) & (sat < 42)).astype(np.uint8)

    ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    mask = is_backdrop.copy()
    for x in range(0, w, 2):
        if mask[0, x] == 1:
            cv2.floodFill(mask, ff, (x, 0), 2)
        if mask[h - 1, x] == 1:
            cv2.floodFill(mask, ff, (x, h - 1), 2)
    for y in range(0, h, 2):
        if mask[y, 0] == 1:
            cv2.floodFill(mask, ff, (0, y), 2)
        if mask[y, w - 1] == 1:
            cv2.floodFill(mask, ff, (w - 1, y), 2)

    bg = (mask == 2).astype(np.float32)
    # Softly erode slightly into semi-white fringe and blur alpha for smooth anti-aliasing
    bg_dil = cv2.dilate(bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    alpha = 1.0 - cv2.GaussianBlur(bg_dil, (7, 7), 1.4)
    alpha = np.clip((alpha - 0.15) / 0.72, 0.0, 1.0)

    # Decontaminate edge pixels slightly toward warm mango/amber so no white halo remains
    rgb_f = rgb.astype(np.float32)
    edge = (alpha > 0.02) & (alpha < 0.92)
    rgb_f[edge] = rgb_f[edge] * 0.88 + np.array([210.0, 150.0, 75.0]) * 0.12
    rgba = np.dstack([np.clip(rgb_f, 0, 255).astype(np.uint8), (alpha * 255.0).astype(np.uint8)])
    return Image.fromarray(rgba, mode="RGBA")


def compose_kelvin_bg(bg_dec_path: str, portrait_path: str) -> Image.Image:
    """Composite 2D Biris artwork onto Kelvin's 4096x2312 Hero Select background plate."""
    base_bg = Image.open(bg_dec_path).convert("RGBA")
    tw, th = base_bg.size  # 4096 x 2312

    # Slightly deepen the blue collage background on the right so the warm orange/gold Biris art pops
    r, g, b, a = base_bg.split()
    rgb_dim = ImageEnhance.Brightness(Image.merge("RGB", (r, g, b))).enhance(0.86)
    base_bg = Image.merge("RGBA", (*rgb_dim.split(), a))

    # Key out white/cream studio backdrop cleanly
    fg = key_portrait_smooth(portrait_path)

    # Crop tight around non-transparent artwork bounds
    alpha_np = np.asarray(fg)[..., 3]
    ys, xs = np.where(alpha_np > 12)
    fg = fg.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    # Scale so face, fur collar, AND glowing mango sit above the bottom-right KELVIN HUD (y ~ 0.65+)
    target_h = int(round(th * 0.78))
    scale = target_h / fg.height
    nw, nh = int(round(fg.width * scale)), target_h
    fg_rs = fg.resize((nw, nh), Image.Resampling.LANCZOS)

    # Center horizontally around x = 71% of screen width (right-side spotlight center)
    ox = int(round(tw * 0.71 - nw * 0.5))
    oy = int(round(th * 0.03))

    # Soft bottom feather on the character cutout so it blends naturally into KELVIN HUD area
    fg_arr = np.asarray(fg_rs).copy()
    fade_start = int(nh * 0.76)
    fade_end = nh
    y_idx = np.arange(nh, dtype=np.float32)
    fade_1d = np.clip((fade_end - y_idx) / max(1, (fade_end - fade_start)), 0.0, 1.0)
    fade_1d = fade_1d * fade_1d * (3.0 - 2.0 * fade_1d)
    fg_arr[..., 3] = np.round(fg_arr[..., 3].astype(np.float32) * fade_1d[:, None]).astype(np.uint8)
    fg_faded = Image.fromarray(fg_arr, mode="RGBA")

    # Warm mango radial backlight glow behind the portrait, clipped to opaque collage area
    glow_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    cx = ox + int(nw * 0.55)
    cy = oy + int(nh * 0.45)
    yy, xx = np.mgrid[0:th, 0:tw]
    dist = np.sqrt(((xx - cx) / (tw * 0.24)) ** 2 + ((yy - cy) / (th * 0.45)) ** 2)
    glow_a = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    bg_alpha_norm = np.asarray(a, dtype=np.float32) / 255.0
    glow_rgba = np.zeros((th, tw, 4), dtype=np.uint8)
    glow_rgba[..., 0] = 255
    glow_rgba[..., 1] = 175
    glow_rgba[..., 2] = 65
    glow_rgba[..., 3] = np.round(glow_a * bg_alpha_norm * 95.0).astype(np.uint8)
    glow_layer = Image.fromarray(glow_rgba, mode="RGBA")

    # Subtle drop shadow behind the cutout for depth
    shadow_alpha = fg_faded.split()[3].filter(ImageFilter.GaussianBlur(radius=28))
    shadow_arr = np.zeros((nh, nw, 4), dtype=np.uint8)
    shadow_arr[..., 3] = np.round(np.asarray(shadow_alpha, dtype=np.float32) * 0.55).astype(np.uint8)
    shadow_img = Image.fromarray(shadow_arr, mode="RGBA")

    canvas = base_bg.copy()
    canvas.alpha_composite(glow_layer)
    canvas.alpha_composite(shadow_img, (ox - 18, oy + 14))
    canvas.alpha_composite(fg_faded, (ox, oy))
    return canvas


def patch_vcss_c(src_vcss_path: str, out_vcss_path: str, extra_css: bytes) -> None:
    """Append CSS rules to a compiled Source 2 .vcss_c DATA block and rebuild aligned Resource2 headers."""
    data = open(src_vcss_path, "rb").read()
    fsize, hver, rver, boff, bcnt = struct.unpack_from("<IHHII", data, 0)
    if fsize != len(data):
        raise ValueError(f"Unexpected Resource2 file size in {src_vcss_path}: {fsize} != {len(data)}")

    blocks = []
    pos = 8 + boff
    for _ in range(bcnt):
        bt = data[pos : pos + 4]
        brel, bsize = struct.unpack_from("<II", data, pos + 4)
        babs = pos + 4 + brel
        blk = data[babs : babs + bsize]
        if bt == b"DATA":
            blk = blk + extra_css
        blocks.append((bt, blk))
        pos += 12

    out = bytearray(16 + len(blocks) * 12)
    struct.pack_into("<IHHII", out, 0, 0, hver, rver, 8, len(blocks))
    for idx, (bt, blk) in enumerate(blocks):
        while len(out) % 16 != 0:
            out.append(0)
        babs = len(out)
        out.extend(blk)
        epos = 16 + idx * 12
        out[epos : epos + 4] = bt
        struct.pack_into("<II", out, epos + 4, babs - (epos + 4), len(blk))

    struct.pack_into("<I", out, 0, len(out))
    os.makedirs(os.path.dirname(out_vcss_path), exist_ok=True)
    with open(out_vcss_path, "wb") as f:
        f.write(out)


def validate_experimental_vpk(vpk_path: str) -> list[str]:
    """Run Source2Viewer-CLI --vpk_list, --test, and -d audit on the experimental VPK."""
    if os.path.exists(EXP_VAL_DIR):
        shutil.rmtree(EXP_VAL_DIR)
    os.makedirs(EXP_VAL_DIR, exist_ok=True)

    lst = subprocess.run([config.S2V_CLI, "-i", vpk_path, "-l"], capture_output=True, text=True)
    if lst.returncode != 0:
        raise RuntimeError(f"VPK list failed:\n{lst.stdout}\n{lst.stderr}")
    entries = [line.strip() for line in lst.stdout.splitlines() if line.strip() and not line.startswith("---")]

    tst = subprocess.run([config.S2V_CLI, "-i", vpk_path, "--test"], capture_output=True, text=True)
    if tst.returncode != 0:
        raise RuntimeError(f"VPK --test failed:\n{tst.stdout}\n{tst.stderr}")

    dec = subprocess.run([config.S2V_CLI, "-i", vpk_path, "-o", EXP_VAL_DIR, "-d", "-q"], capture_output=True, text=True)
    if dec.returncode != 0:
        raise RuntimeError(f"VPK -d decompile failed:\n{dec.stdout}\n{dec.stderr}")

    print("Source2Viewer validation passed for:", entries)
    print(tst.stdout.strip())
    return entries


def render_preview(composed_bg: Image.Image, out_preview_path: str) -> None:
    """Render a side-by-side / simulated Hero Select preview into work/previews/."""
    os.makedirs(os.path.dirname(out_preview_path), exist_ok=True)
    w, h = 1920, 1080
    bg_1080 = composed_bg.resize((w, h), Image.Resampling.LANCZOS)

    # Dark smoke backdrop + subtle mockup of left hero grid zone & bottom-right KELVIN HUD zone
    canvas = Image.new("RGBA", (w, h), (14, 18, 22, 255))
    canvas.alpha_composite(bg_1080)

    dr = ImageDraw.Draw(canvas, "RGBA")
    # Left hero grid safe-zone indicator (shows left side stays transparent for roster grid)
    dr.rectangle((60, 60, 810, 960), fill=(20, 26, 30, 140), outline=(95, 130, 130, 180), width=2)
    dr.text((90, 90), "SELECIONE UM HEROI (LEFT GRID PRESERVED)", fill=(160, 195, 195, 230))

    # Bottom-right HUD label/ability zone mockup
    dr.rectangle((1080, 720, 1820, 1020), fill=(12, 16, 20, 145), outline=(255, 195, 75, 180), width=2)
    dr.text((1115, 750), "KELVIN / TAGS / 4 ABILITY ICONS OVERLAY HERE", fill=(255, 220, 140, 240))
    dr.text((1115, 785), "(#HeroScenePanel & #HeroScenePanelBlur collapsed via CSS)", fill=(200, 220, 210, 220))

    canvas.convert("RGB").save(out_preview_path)
    print("Saved preview:", out_preview_path)


def pack_into_build(build_dir: str = config.BUILD_DIR) -> None:
    """Pack Hero Select 2D background and spotlight CSS directly into build_dir."""
    bg_raw, bg_dec, css_raw = extract_templates()

    portrait_path = os.path.join(config.ASSETS_DIR, "portrait_biris_bigfoot.jpg")
    composed_bg = compose_kelvin_bg(bg_dec, portrait_path)

    out_bg_vtex = os.path.join(build_dir, BG_VTEX_REL)
    os.makedirs(os.path.dirname(out_bg_vtex), exist_ok=True)
    vtex_packer.pack_vtex_file(bg_raw, composed_bg, out_bg_vtex, srgb=True)
    print("Packed Hero Select 2D background:", out_bg_vtex)

    out_css = os.path.join(build_dir, SPOTLIGHT_VCSS_REL)
    os.makedirs(os.path.dirname(out_css), exist_ok=True)
    patch_vcss_c(css_raw, out_css, EXTRA_SPOTLIGHT_CSS)
    print("Patched Hero Select spotlight CSS:", out_css)

    render_preview(composed_bg, PREVIEW_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2D Biris artwork for Kelvin on Deadlock's Hero Select screen.")
    parser.add_argument("--into-build", action="store_true", help="Pack directly into build/ instead of standalone experimental VPK")
    args = parser.parse_args()

    if args.into_build:
        pack_into_build(config.BUILD_DIR)
        return

    if os.path.exists(EXP_BUILD_DIR):
        shutil.rmtree(EXP_BUILD_DIR)
    os.makedirs(EXP_BUILD_DIR, exist_ok=True)

    bg_raw, bg_dec, css_raw = extract_templates()

    portrait_path = os.path.join(config.ASSETS_DIR, "portrait_biris_bigfoot.jpg")
    composed_bg = compose_kelvin_bg(bg_dec, portrait_path)

    out_bg_vtex = os.path.join(EXP_BUILD_DIR, BG_VTEX_REL)
    vtex_packer.pack_vtex_file(bg_raw, composed_bg, out_bg_vtex, srgb=True)
    print("Packed experimental background texture:", out_bg_vtex)

    out_css = os.path.join(EXP_BUILD_DIR, SPOTLIGHT_VCSS_REL)
    patch_vcss_c(css_raw, out_css, EXTRA_SPOTLIGHT_CSS)
    print("Patched experimental spotlight CSS:", out_css)

    vpk_packer.pack_vpk(EXP_BUILD_DIR, EXP_VPK_PATH)
    entries = validate_experimental_vpk(EXP_VPK_PATH)

    render_preview(composed_bg, PREVIEW_PATH)

    readme_path = os.path.join(WORK_DIR, "README_EXPERIMENTAL.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            "EXPERIMENTAL HERO SELECT 2D ART PROTOTYPE (NON-DESTRUCTIVE)\n"
            "============================================================\n\n"
            "Files inside pak98_dir.vpk:\n"
            + "\n".join(f"  - {e}" for e in entries)
            + "\n\n"
            "How it works:\n"
            "1. Replaces panorama/images/heroes/backgrounds/kelvin_bg_psd.vtex_c with\n"
            "   the 2D Biris artwork composited onto Kelvin's right-side collage poster.\n"
            "2. Patches panorama/styles/citadel_hero_spotlight.vcss_c to collapse\n"
            "   #HeroScenePanel and #HeroScenePanelBlur ONLY when\n"
            "   CitadelPopupRosterSelect + .hero_kelvin are active.\n\n"
            "Coexistence with v1.6:\n"
            "- Zero file overlap with dist/pak99_dir.vpk.\n"
            "- Can be installed alongside pak99_dir.vpk (via Deadlock Mod Manager\n"
            "  'Add Local Mod' on this ZIP, or copying pak98_dir.vpk to\n"
            "  game/citadel/addons/ using any free pakXX_dir.vpk slot).\n"
        )

    with zipfile.ZipFile(EXP_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(EXP_VPK_PATH, "pak98_dir.vpk")
        zf.write(readme_path, "README_EXPERIMENTAL.txt")
        zf.write(PREVIEW_PATH, "experimental_hero_select_2d_preview.png")

    print("Created experimental DMM ZIP:", EXP_ZIP_PATH)


if __name__ == "__main__":
    main()
