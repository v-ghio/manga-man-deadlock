"""Package build/ into VPK & Deadlock Mod Manager ZIP, then validate 100% of packed assets."""

import os
import shutil
import subprocess
import sys
import zipfile
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vpk_packer
import config

BASE_DIR = config.BASE_DIR
BUILD_DIR = config.BUILD_DIR
DIST_DIR = config.DIST_DIR
TEX_DIR = config.TEX_DIR
PREV_DIR = config.PREV_DIR
VAL_DIR = config.VAL_DIR
S2V_CLI = config.S2V_CLI


def build_summary_sheet(out_path: str) -> None:
    """Create a 1600x1000 showcase sheet of the final Homem Manga (Biris) mod."""
    sheet = Image.new("RGB", (1600, 1000), (22, 24, 22))
    dr = ImageDraw.Draw(sheet)

    # Left: 3D character render (960x960)
    r3d = Image.open(os.path.join(PREV_DIR, "kelvin_biris_3d.png")).convert("RGB").resize((940, 940), Image.Resampling.LANCZOS)
    sheet.paste(r3d, (20, 40))
    dr.text((20, 14), "HOMEM MANGA (BIRIS / PE GRANDE DA MANGA) - 3D MODEL PREVIEW", fill=(255, 195, 65))

    # Top-right: Hero Cards + HUD Icons
    card = Image.open(os.path.join(TEX_DIR, "ui_kelvin_card_psd.png")).convert("RGBA")
    card_bg = Image.new("RGBA", card.size, (38, 48, 34, 255))
    card_bg.alpha_composite(card)
    sheet.paste(card_bg.convert("RGB").resize((220, 298), Image.Resampling.LANCZOS), (985, 45))

    sm = Image.open(os.path.join(TEX_DIR, "ui_kelvin_sm_psd.png")).convert("RGBA")
    sm_bg = Image.new("RGBA", sm.size, (38, 48, 34, 255))
    sm_bg.alpha_composite(sm)
    sheet.paste(sm_bg.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS), (1225, 45))

    dr.text((985, 22), "HERO PORTRAIT & MINIMAP ICON", fill=(255, 195, 65))

    # 4 HUD icons row
    icon_files = [
        ("S1", "ui_freezing_grenade_psd.png"),
        ("S2", "ui_ice_path_psd.png"),
        ("S3", "ui_ice_beam_psd.png"),
        ("S4", "ui_frozen_shelter_psd.png"),
    ]
    for i, (lbl, fn) in enumerate(icon_files):
        ic = Image.open(os.path.join(TEX_DIR, fn)).convert("RGBA")
        bg = Image.new("RGBA", ic.size, (30, 36, 30, 255))
        bg.alpha_composite(ic)
        x = 1225 + (i % 2) * 160
        y = 190 + (i // 2) * 85
        sheet.paste(bg.convert("RGB").resize((76, 76), Image.Resampling.LANCZOS), (x, y))
        dr.text((x + 82, y + 28), lbl, fill=(220, 240, 200))

    # Bottom-right: 4 Skill Texture Previews (2x2 grid)
    skill_panels = [
        ("SKILL 1: MANGA-GRANADA & SUCO", os.path.join(TEX_DIR, "skill1_mango_juice_puddle.png")),
        ("SKILL 2: GALHO CARREGADO", os.path.join(TEX_DIR, "skill2_ice_path_color.png")),
        ("SKILL 3: JATO DE SUCO DE MANGA PASSADA", os.path.join(TEX_DIR, "skill3_rotten_mango_beam.png")),
        ("SKILL 4: MANGA GIGANTE (ULT)", os.path.join(PREV_DIR, "giant_mango_ult_3d.png") if os.path.exists(os.path.join(PREV_DIR, "giant_mango_ult_3d.png")) else os.path.join(TEX_DIR, "skill4_ice_dome_color.png")),
    ]
    for i, (lbl, fpath) in enumerate(skill_panels):
        fn = os.path.basename(fpath)
        im = Image.open(fpath)
        if fn in ("skill2_ice_path_color.png", "skill4_ice_dome_color.png", "giant_mango_ult_3d.png"):
            # Alpha stores Metalness=0 in PBR or preview is already opaque RGB
            tile_view = im.convert("RGB").resize((270, 270), Image.Resampling.LANCZOS)
        else:
            im = im.convert("RGBA")
            bg = Image.new("RGBA", (270, 270), (18, 20, 18, 255))
            bg.alpha_composite(im.resize((270, 270), Image.Resampling.LANCZOS))
            tile_view = bg.convert("RGB")
        x = 985 + (i % 2) * 295
        y = 395 + (i // 2) * 295
        sheet.paste(tile_view, (x, y))
        dr.text((x, y - 18), lbl, fill=(140, 235, 130))

    sheet.save(out_path)
    print("Saved final summary sheet:", out_path)


def validate_vpk(vpk_path: str) -> int:
    """List and decompile 100% of files inside vpk_path via Source2Viewer-CLI."""
    if os.path.exists(VAL_DIR):
        shutil.rmtree(VAL_DIR)
    os.makedirs(VAL_DIR, exist_ok=True)

    # 1. List VPK contents
    lst = subprocess.run([S2V_CLI, "-i", vpk_path, "-l"], capture_output=True, text=True)
    if lst.returncode != 0:
        raise RuntimeError(f"VPK list failed:\n{lst.stderr}")
    vpk_files = [l.strip() for l in lst.stdout.splitlines() if l.strip() and not l.startswith("---")]
    print(f"VPK contains {len(vpk_files)} compiled files.")

    # 2. Decompile all files in VPK (excluding .vmdl_c glTF heavy mesh dump? No, test ALL with -d --threads 8!)
    dec = subprocess.run(
        [S2V_CLI, "-i", vpk_path, "-o", VAL_DIR, "-d", "--threads", "8", "-q"],
        capture_output=True,
        text=True,
    )
    print("Decompile exit code:", dec.returncode)
    if dec.stdout.strip():
        print("STDOUT:", dec.stdout.strip()[-1000:])
    if dec.stderr.strip():
        print("STDERR:", dec.stderr.strip()[-1000:])
    if dec.returncode != 0:
        raise RuntimeError("Source2Viewer-CLI decompilation audit returned non-zero exit code!")

    # Count decompiled outputs
    out_cnt = sum(len(files) for _, _, files in os.walk(VAL_DIR))
    print(f"Verified decompiled files on disk: {out_cnt}")
    return len(vpk_files)


def main() -> None:
    os.makedirs(DIST_DIR, exist_ok=True)
    pak99 = os.path.join(DIST_DIR, "pak99_dir.vpk")
    named_vpk = os.path.join(DIST_DIR, "Homem_Manga_Kelvin_Biris.vpk")
    dmm_zip = os.path.join(DIST_DIR, "Homem_Manga_Kelvin_DMM.zip")

    vpk_packer.pack_vpk(BUILD_DIR, pak99)
    shutil.copy2(pak99, named_vpk)

    summary_img = os.path.join(PREV_DIR, "final_summary_sheet.png")
    build_summary_sheet(summary_img)

    total_files = validate_vpk(pak99)

    readme_path = os.path.join(DIST_DIR, "README.txt")
    if config.SKILL2_FLOOR == "casca":
        skill2_txt = (
            "- Skill 2 (Caminho): o caminho virou um galho de mangueira carregado, com\n"
            "  chao de casca de manga madura (e o adesivo 7K), raminhos nas beiradas,\n"
            "  folhas caindo e mangas penduradas embaixo do galho.\n"
        )
    else:
        skill2_txt = (
            "- Skill 2 (Caminho): o caminho virou um galho de mangueira carregado:\n"
            "  casca de galho velho com relevo, liquen e umas manchinhas brancas de\n"
            "  podre, raminhos nas beiradas, folhas caindo e mangas penduradas embaixo.\n"
        )
    readme_txt = (
        "=============================================================\n"
        "  HOMEM MANGA (BIRIS / PE GRANDE DA MANGA) - SKIN PARA KELVIN\n"
        "=============================================================\n\n"
        "CONTEUDO DA SKIN:\n"
        "- Personagem: Rosto do Biris com toque Pe Grande da Manga, capa laranja,\n"
        "  roupa verde com a mangueira podre do Biris (tronco, galhos, folhas e\n"
        "  mangas), botas peludas com respingos de manga e mochilas/cantis de suco.\n"
        "- Arma: boneco de madeira com nariz de mentiroso bem comprido, raminhos\n"
        "  com folhas e duas mangas penduradas na ponta (os tiros saem do nariz).\n"
        "- Skill 1 (Granada): uma manga de verdade (cabinho e folha) no lugar da\n"
        "  granada; ao estourar, uma poca de suco marca a area toda e uma coroa de\n"
        "  suco sobe na borda, com gotas espirrando pra todo lado. Quem e atingido\n"
        "  fica laranja de suco de manga, pingando.\n"
        + skill2_txt +
        "- Skill 3 (Raio): Jato de suco de manga passada; no acerto um 'pof' de\n"
        "  mofo com respingos de suco, e mosquinhas de fruta pousam no inimigo.\n"
        "- Skill 4 (Redoma): por fora continua a manga gigante; por dentro, quem\n"
        "  estiver na ult fica numa arena rodeada de mangueiras carregadas de manga,\n"
        "  com um buraco de ceu no alto. No chao, um anel de suco dourado.\n"
        "- HUD & Retratos: Retrato customizado do Biris e 4 icones de habilidade.\n\n"
        "COMO INSTALAR NO DEADLOCK MOD MANAGER (RECOMENDADO):\n"
        "1. Abra o Deadlock Mod Manager.\n"
        "2. Clique em 'Add Local Mod' (ou arraste este arquivo ZIP / pak99_dir.vpk\n"
        "   para a janela do Deadlock Mod Manager).\n"
        "3. Ative o mod na sua biblioteca e clique em Launch Game.\n\n"
        "INSTALACAO MANUAL (ALTERNATIVA):\n"
        "Copie o arquivo 'pak99_dir.vpk' para a pasta:\n"
        "  <Sua Pasta Steam>\\steamapps\\common\\Deadlock\\game\\citadel\\addons\\\n"
        "(Se ja existir outro pak99_dir.vpk, renomeie para o proximo numero livre,\n"
        "por exemplo pak98_dir.vpk, pak10_dir.vpk, etc.)\n"
    )
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_txt)

    with zipfile.ZipFile(dmm_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pak99, "pak99_dir.vpk")
        zf.write(readme_path, "README.txt")
        zf.write(summary_img, "preview_homem_manga.png")

    print(f"DONE! Total files in VPK: {total_files}")
    print(f"VPK: {pak99} ({os.path.getsize(pak99)/(1024*1024):.2f} MB)")
    print(f"DMM ZIP: {dmm_zip} ({os.path.getsize(dmm_zip)/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
