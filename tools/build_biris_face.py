"""Bake Biris's facial likeness from reference photos onto Kelvin's 3D head UV map."""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preview_3d

BASE_DIR = r"e:\Scripts e Ferramentas\Manga-man"
UV_DIR = os.path.join(BASE_DIR, "work", "uvs")
REF_DIR = os.path.join(BASE_DIR, "work", "refs")
OUT_DIR = os.path.join(BASE_DIR, "work", "textures")
os.makedirs(OUT_DIR, exist_ok=True)


BIRIS_V2_JPG = r"C:\Users\Usuario\.gemini\antigravity\brain\851266f1-acff-4140-8b49-02f22c32c7d6\biris_deadlock_face_texture_v2_1797370839094.jpg"
SCULPTED_GLB = os.path.join(UV_DIR, "kelvin_biris_sculpted.glb")


def prepare_stylized_biris() -> tuple[np.ndarray, dict, np.ndarray]:
    """Load the hand-painted Deadlock-style Biris face portrait and return RGB array + landmarks + sampled skin tone."""
    im = Image.open(BIRIS_V2_JPG).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    # Measured from biris_v2_grid.png (1024x1024, already perfectly upright/level):
    le = [364.0, 444.0]
    re = [644.0, 444.0]
    nose = [504.0, 595.0]
    mouth = [504.0, 692.0]
    chin = [504.0, 935.0]
    # Sample uniform forehead/background skin tone directly from the painting
    skin_patch = arr[250:310, 460:550]
    biris_skin = skin_patch.mean(axis=(0, 1)).astype(np.float32)

    Image.fromarray(arr.astype(np.uint8)).save(os.path.join(OUT_DIR, "biris_deskewed_debug.png"))
    return arr, {
        "le": le,
        "re": re,
        "nose": nose,
        "mouth": mouth,
        "chin": chin,
    }, biris_skin


def build_normal_and_ao_maps(cheek_mask_uv: np.ndarray) -> None:
    """Smooth Kelvin's angry V-furrow brow normal & AO creases so Deadlock lighting matches Biris's friendly face."""
    dec_dir = os.path.join(BASE_DIR, "extracted", "decompiled", "models", "heroes_staging", "kelvin", "materials")
    nrm_src = np.asarray(Image.open(os.path.join(dec_dir, "kelvin_1001_normal_png_f6195359.png")).convert("RGBA"), dtype=np.float32)
    ao_src = np.asarray(Image.open(os.path.join(dec_dir, "kelvin_1001_ao_png_12fd5980.png")).convert("RGBA"), dtype=np.float32)

    h, w = nrm_src.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    face_island = ((xx > 260) & (xx < 960) & (yy > 530) & (yy < 1010)).astype(np.float32)
    mouth_island = ((xx > 440) & (xx < 830) & (yy > 1340) & (yy < 1880)).astype(np.float32)
    smooth_mask = np.clip(np.maximum(np.maximum(face_island, mouth_island), cheek_mask_uv), 0.0, 1.0)
    smooth_mask = cv2.GaussianBlur(smooth_mask, (31, 31), 10.0)[..., None]

    # Blend RGB normals 75% toward neutral tangent normal (128, 128, 255), keeping exact Alpha roughness intact
    neutral = np.array([128.0, 128.0, 255.0], dtype=np.float32)
    nrm_out = nrm_src.copy()
    nrm_out[..., :3] = nrm_src[..., :3] * (1.0 - 0.75 * smooth_mask) + neutral[None, None, :] * (0.75 * smooth_mask)
    nrm_img = Image.fromarray(np.clip(nrm_out, 0, 255).astype(np.uint8), mode="RGBA")
    nrm_img.save(os.path.join(OUT_DIR, "kelvin_1001_normal_biris.png"))

    # Lift dark brow-furrow & beard-ridge AO shadows across the face/shaved cheeks to bright soft skin AO
    ao_out = ao_src.copy()
    ao_lifted = np.maximum(ao_src[..., :3], 222.0)
    ao_out[..., :3] = ao_src[..., :3] * (1.0 - smooth_mask) + ao_lifted * smooth_mask
    ao_img = Image.fromarray(np.clip(ao_out, 0, 255).astype(np.uint8), mode="RGBA")
    ao_img.save(os.path.join(OUT_DIR, "kelvin_1001_ao_biris.png"))
    print("Saved smoothed Biris normal & AO maps!")


def build_head_texture() -> Image.Image:
    """Project Biris onto Kelvin's head UV texture while recoloring hair, beard, and goggle strap."""
    base_rgb = np.asarray(Image.open(os.path.join(UV_DIR, "head_color_rgb.png")).convert("RGB"), dtype=np.float32)
    h, w = base_rgb.shape[:2]

    # Step 1: Recolor base UV regions cleanly BEFORE 3D projection (always test original base_rgb!)
    out = base_rgb.copy()
    r0, g0, b0 = base_rgb[..., 0], base_rgb[..., 1], base_rgb[..., 2]
    lum0 = (0.299 * r0 + 0.587 * g0 + 0.114 * b0)
    yy, xx = np.mgrid[0:h, 0:w]
    in_strap = (yy < 590) & ((xx < 610) | ((xx > 1180) & (xx < 1850)))

    # Stylized Deadlock Biris portrait + exact sampled warm skin tone
    biris, lm, biris_skin = prepare_stylized_biris()
    bh, bw = biris.shape[:2]

    # Recolor Kelvin's rusty red-orange hair/beard base & frosted white hair patches to Biris's rich dark chestnut brown
    is_red_hair = (r0 > 105) & (g0 < 105) & (b0 < 85) & ((r0 - b0) > 32)
    lum_h = np.clip(lum0 / 100.0, 0.55, 1.35)
    hair_rgb = np.stack([76.0 * lum_h, 46.0 * lum_h, 28.0 * lum_h], axis=-1)
    out[is_red_hair] = np.clip(hair_rgb[is_red_hair], 0, 255)

    # Clear frosted grey/white patches on temples, sideburns, mustache chevron, and right-side hair spikes
    is_frost_grey = (np.abs(r0 - g0) < 28) & (np.abs(g0 - b0) < 28) & (r0 > 125)
    is_frost_hair = is_frost_grey & (~in_strap)
    out[is_frost_hair] = [74.0, 45.0, 27.0]

    # Erase Kelvin's original angry V-shaped eyebrows inside the upper face island cleanly BEFORE 3D projection!
    in_brow_box = (xx > 340) & (xx < 880) & (yy > 585) & (yy < 805)
    is_brow_pixel = in_brow_box & (~in_strap) & (((r0 - b0) > 22) & (r0 < 175))
    out[is_brow_pixel] = biris_skin

    # Repaint the two headband/goggle strap islands at top from white/blue to mango-orange + forest-green stripe!
    is_blue_stripe = in_strap & (b0 > r0 + 25)
    is_white_strap = in_strap & (r0 > 150) & (g0 > 150) & (b0 > 150) & (~is_blue_stripe)
    out[is_white_strap] = [245.0, 118.0, 18.0]  # vibrant mango-orange strap
    out[is_blue_stripe] = [38.0, 118.0, 36.0]    # lush mango-leaf green center stripe

    # Step 2: 3D-to-UV projection of stylized Biris onto the sculpted 3D head mesh
    k_eye_sep = 0.0798
    k_eye_y = 2.2512
    b_eye_sep = lm["re"][0] - lm["le"][0]
    b_eye_cx = (lm["le"][0] + lm["re"][0]) * 0.5
    b_eye_cy = (lm["le"][1] + lm["re"][1]) * 0.5
    px_per_unit = b_eye_sep / k_eye_sep
    y_stretch = 0.90

    mesh_path = SCULPTED_GLB if os.path.exists(SCULPTED_GLB) else os.path.join(UV_DIR, "kelvin_mats.glb")
    prims = preview_3d.load_glb(mesh_path)
    # In sculpted GLB material name may be 'mat', where primitive 0 is kelvin_explorer_head
    head_prim = next((p for p in prims if "head" in p[0].lower()), prims[0])
    pos, nrm, uv, inds = head_prim[1], head_prim[2], head_prim[3], head_prim[4]

    proj_rgb = np.zeros((h, w, 3), dtype=np.float32)
    proj_w = np.zeros((h, w), dtype=np.float32)
    cheek_shave = np.zeros((h, w), dtype=np.float32)

    for i in range(len(inds)):
        a, b_i, c = inds[i]
        ua, va = uv[a, 0] * (w - 1), uv[a, 1] * (h - 1)
        ub, vb = uv[b_i, 0] * (w - 1), uv[b_i, 1] * (h - 1)
        uc, vc = uv[c, 0] * (w - 1), uv[c, 1] * (h - 1)

        bx0 = max(0, int(np.floor(min(ua, ub, uc))))
        bx1 = min(w - 1, int(np.ceil(max(ua, ub, uc))))
        by0 = max(0, int(np.floor(min(va, vb, vc))))
        by1 = min(h - 1, int(np.ceil(max(va, vb, vc))))
        if bx1 < bx0 or by1 < by0:
            continue

        denom = (vb - vc) * (ua - uc) + (uc - ub) * (va - vc)
        if abs(denom) < 1e-6:
            continue
        inv_d = 1.0 / denom

        px = np.arange(bx0, bx1 + 1, dtype=np.float32)[None, :] + 0.5
        py = np.arange(by0, by1 + 1, dtype=np.float32)[:, None] + 0.5
        w0 = ((vb - vc) * (px - uc) + (uc - ub) * (py - vc)) * inv_d
        w1 = ((vc - va) * (px - uc) + (ua - uc) * (py - vc)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not np.any(inside):
            continue

        wx = w0[inside] * pos[a, 0] + w1[inside] * pos[b_i, 0] + w2[inside] * pos[c, 0]
        wy = w0[inside] * pos[a, 1] + w1[inside] * pos[b_i, 1] + w2[inside] * pos[c, 1]
        wz = w0[inside] * pos[a, 2] + w1[inside] * pos[b_i, 2] + w2[inside] * pos[c, 2]
        nz = w0[inside] * nrm[a, 2] + w1[inside] * nrm[b_i, 2] + w2[inside] * nrm[c, 2]

        # Project stylized Biris face cleanly across front face, clean cheeks, parted mustache & chin goatee
        bx_f = b_eye_cx + wx * px_per_unit
        by_f = b_eye_cy - (wy - k_eye_y) * px_per_unit * y_stretch - 4.0

        w_face = np.clip((nz - 0.05) / 0.32, 0.0, 1.0)
        w_z = np.clip((wz - 0.015) / 0.04, 0.0, 1.0)
        x_lim = np.where(wy < 2.178, 0.042, 0.068)
        w_x = np.clip(1.0 - (np.abs(wx) - x_lim) / 0.024, 0.0, 1.0)
        w_top = np.clip(1.0 - (wy - 2.316) / 0.022, 0.0, 1.0)
        w_bot = np.clip((wy - 2.126) / 0.028, 0.0, 1.0)
        in_photo = (bx_f >= 2) & (bx_f < bw - 3) & (by_f >= 2) & (by_f < bh - 3)
        alpha = w_face * w_z * w_x * w_top * w_bot * in_photo.astype(np.float32)

        # Clean-shave cheek mask: replace Kelvin's high cheek beard with smooth Biris cheek skin
        w_cheek = (
            np.clip((wy - 2.155) / 0.022, 0.0, 1.0)
            * np.clip(1.0 - (wy - 2.222) / 0.020, 0.0, 1.0)
            * np.clip((np.abs(wx) - 0.034) / 0.018, 0.0, 1.0)
            * np.clip(1.0 - (np.abs(wx) - 0.095) / 0.020, 0.0, 1.0)
            * np.clip((wz - 0.005) / 0.035, 0.0, 1.0)
        )

        ix = np.clip(np.round(bx_f).astype(np.int32), 0, bw - 1)
        iy = np.clip(np.round(by_f).astype(np.int32), 0, bh - 1)
        sampled = biris[iy, ix]

        sub_rgb = proj_rgb[by0 : by1 + 1, bx0 : bx1 + 1]
        sub_w = proj_w[by0 : by1 + 1, bx0 : bx1 + 1]
        sub_c = cheek_shave[by0 : by1 + 1, bx0 : bx1 + 1]
        sub_c[inside] = np.maximum(sub_c[inside], w_cheek)
        cur_rgb = sub_rgb[inside]
        cur_w = sub_w[inside]
        take = alpha > cur_w
        if np.any(take):
            cur_rgb[take] = sampled[take]
            cur_w[take] = alpha[take]
            sub_rgb[inside] = cur_rgb
            sub_w[inside] = cur_w

    # Restrict 3D projection & shaved cheeks strictly to face/lower beard UV islands (never goggle straps or ears)
    proj_w[in_strap] = 0.0
    proj_w[xx > 1050] = 0.0
    proj_w[yy < 520] = 0.0
    cheek_shave[in_strap] = 0.0
    cheek_shave[xx > 1050] = 0.0
    cheek_shave[yy < 520] = 0.0
    cheek_shave = cv2.GaussianBlur(cheek_shave, (15, 15), 4.0)

    dil_rgb = cv2.inpaint(proj_rgb.astype(np.uint8), (proj_w <= 0.05).astype(np.uint8), 3, cv2.INPAINT_NS).astype(np.float32)
    proj_w_smooth = cv2.GaussianBlur(proj_w, (11, 11), 3.0)
    proj_w_smooth[in_strap] = 0.0
    proj_w_smooth[xx > 1050] = 0.0
    proj_w_smooth[yy < 520] = 0.0
    proj_w_3 = np.clip(proj_w_smooth, 0.0, 1.0)[..., None]

    # Clean-shave Kelvin's high cheek beard into warm shaded Biris cheek skin
    cheek_lum = np.clip(lum0 / 120.0, 0.78, 1.08)[..., None]
    shaved_cheek_rgb = np.clip(biris_skin[None, None, :] * cheek_lum, 0, 255)
    cs_w = np.clip(cheek_shave, 0.0, 1.0)[..., None]
    out = out * (1.0 - cs_w) + shaved_cheek_rgb * cs_w

    # Recolor Kelvin's original peach skin pixels (excluding temple hair spikes & straps) toward Biris's warm skin tone
    in_temple_spikes = (xx > 1250) & (xx < 1650) & (yy > 620) & (yy < 1420)
    is_orig_skin = (r0 > 145) & (g0 > 105) & (b0 > 85) & (~in_strap) & (~in_temple_spikes) & (r0 > b0 + 15) & (~is_brow_pixel)
    skin_lum = np.clip(lum0 / 155.0, 0.74, 1.16)
    out[is_orig_skin] = np.clip(biris_skin[None, None, :] * skin_lum[..., None], 0, 255)[is_orig_skin]
    # Force frosted/blonde temple hair spikes on right-side UV islands to rich dark chestnut hair
    out[in_temple_spikes & (lum0 > 60)] = [76.0, 46.0, 28.0]

    # Composite projected stylized Biris face onto UV map!
    final_rgb = out * (1.0 - proj_w_3) + dil_rgb * proj_w_3
    final_rgb = np.clip(final_rgb, 0, 255).astype(np.uint8)

    # Also build smoothed normal & AO maps matching the friendly relaxed Biris face + shaved cheeks
    build_normal_and_ao_maps(cheek_shave)

    # Playful "Pé Grande da Manga" details: subtle shaggy hair strands, a tiny golden mango-juice drip on beard, and 2 mango leaves in hair!
    pil_rgb = Image.fromarray(final_rgb, mode="RGB")
    dr = ImageDraw.Draw(pil_rgb)
    # Subtle golden mango-juice drip on lower-right beard front (3D beard tip area around x=1060..1120, y=1550..1620 -> actually bake via 3D or draw on top hair!)
    # Draw two crisp green mango leaves on top hair swoosh (x=960, y=140 and x=1620, y=200)
    for lx, ly, ang in [(660, 165, -25), (1560, 220, 20), (310, 175, 15)]:
        dr.polygon([(lx, ly), (lx + 42, ly - 18), (lx + 72, ly + 8), (lx + 32, ly + 22)], fill=(46, 134, 48))
        dr.line([(lx + 4, ly + 2), (lx + 65, ly + 6)], fill=(120, 195, 70), width=3)
    # Subtle golden mango juice droplet on the lower-right mustache/beard corner (leaves mouth smirk clean)
    dr.ellipse([668, 1628, 696, 1672], fill=(246, 140, 16))
    dr.ellipse([674, 1635, 684, 1648], fill=(255, 212, 82))
    final_rgb = np.asarray(pil_rgb)

    # Restore exact original Alpha (metalness=0 for skin/hair) from decompiled kelvin_1001_color
    orig_rgba = Image.open(os.path.join(BASE_DIR, "extracted", "decompiled", "models", "heroes_staging", "kelvin", "materials", "kelvin_1001_color_png_1af20abd.png")).convert("RGBA")
    orig_a = np.asarray(orig_rgba)[..., 3]
    final_rgba = np.dstack([final_rgb, orig_a])
    res_img = Image.fromarray(final_rgba, mode="RGBA")
    res_img.save(os.path.join(OUT_DIR, "kelvin_1001_color_biris.png"))
    Image.fromarray(final_rgb, mode="RGB").save(os.path.join(OUT_DIR, "kelvin_1001_color_biris_rgb.png"))
    print("Saved Biris head texture!")
    return res_img


if __name__ == "__main__":
    build_head_texture()
    # Render 3D head-only preview from the sculpted kelvin_biris_sculpted.glb!
    mesh_path = SCULPTED_GLB if os.path.exists(SCULPTED_GLB) else os.path.join(UV_DIR, "kelvin_mats.glb")
    raw_prims = preview_3d.load_glb(mesh_path)
    if os.path.exists(SCULPTED_GLB) and len(raw_prims) >= 2:
        prims = [
            ("kelvin_explorer_head", *raw_prims[0][1:]),
            ("kelvin_explorer_eye", *raw_prims[1][1:]),
        ]
    else:
        prims = [p for p in raw_prims if "head" in p[0].lower() or "eye" in p[0].lower()]
    biris_rgb = np.asarray(Image.open(os.path.join(OUT_DIR, "kelvin_1001_color_biris_rgb.png")).convert("RGB"), dtype=np.float32)
    # Warm hazel eye texture
    eye_im = Image.open(os.path.join(BASE_DIR, "extracted", "decompiled", "models", "heroes_staging", "kelvin", "materials", "kelvin_1004_color_png_8e0b48e5.png")).convert("RGB")
    eye_arr = np.asarray(eye_im, dtype=np.float32)
    # Shift blue iris to warm hazel brown
    blue_iris = eye_arr[..., 2] > eye_arr[..., 0] + 15
    eye_arr[blue_iris] = [105.0, 74.0, 42.0]
    Image.fromarray(eye_arr.astype(np.uint8)).save(os.path.join(OUT_DIR, "kelvin_1004_color_hazel.png"))

    texs = {"kelvin_explorer_head": biris_rgb, "kelvin_explorer_eye": eye_arr}
    p_front = preview_3d.render_view(prims, texs, 0, 0, 512, 512, target=[0.0, 2.23, 0.04], scale_mul=3.2)
    p_34 = preview_3d.render_view(prims, texs, 32, -5, 512, 512, target=[0.0, 2.23, 0.04], scale_mul=3.2)
    p_side = preview_3d.render_view(prims, texs, 80, 0, 512, 512, target=[0.0, 2.23, 0.04], scale_mul=3.2)
    sheet = Image.new("RGB", (1536, 512))
    sheet.paste(p_front, (0, 0))
    sheet.paste(p_34, (512, 0))
    sheet.paste(p_side, (1024, 0))
    sheet.save(os.path.join(BASE_DIR, "work", "previews", "biris_head_3d_test.png"))
    print("Saved 3D Biris head preview!")
