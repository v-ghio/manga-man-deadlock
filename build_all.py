"""One-command collaborative build orchestrator for Homem Manga (Kelvin) Deadlock mod."""

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
sys.path.insert(0, TOOLS_DIR)

import config


def run_step(script_name: str, *extra_args: str) -> None:
    path = os.path.join(TOOLS_DIR, script_name)
    print(f"\n==================== {script_name} ====================")
    res = subprocess.run([sys.executable, path, *extra_args], cwd=REPO_ROOT)
    if res.returncode != 0:
        raise SystemExit(f"Step failed ({res.returncode}): {script_name}")


def check_prerequisites() -> str:
    missing = []
    if not os.path.isfile(config.S2V_CLI):
        missing.append(
            "  - tools/Source2Viewer-CLI.exe -> https://github.com/ValveResourceFormat/ValveResourceFormat/releases"
        )
    if not os.path.isfile(config.TEXCONV_EXE):
        missing.append(
            "  - tools/texconv.exe -> https://github.com/microsoft/DirectXTex/releases"
        )
    if missing:
        raise SystemExit("Missing external tools:\n" + "\n".join(missing))
    citadel_dir = config.find_deadlock_citadel_dir(required=True)
    print(f"Deadlock detected at: {citadel_dir}")
    return citadel_dir


def ensure_extra_vanilla_assets(citadel_dir: str) -> None:
    """Ensure extra vanilla Kelvin files (kelvin_v2, normal/AO, gun normal/AO, snowflake_normal) are extracted."""
    vpk = os.path.join(citadel_dir, "pak01_dir.vpk")
    extra_files = [
        ("models/heroes_staging/kelvin_v2/kelvin.vmdl_c", False),
        ("models/heroes_staging/kelvin/materials/kelvin_1001_normal_png_f6195359.vtex_c", True),
        ("models/heroes_staging/kelvin/materials/kelvin_1001_ao_png_12fd5980.vtex_c", True),
        ("models/heroes_staging/kelvin/materials/kelvin_gun_normal_png_52ed88d2.vtex_c", True),
        ("models/heroes_staging/kelvin/materials/kelvin_gun_ao_png_1b0469d7.vtex_c", True),
        ("materials/particle/snowflake/snowflake_normal.vtex_c", False),
        ("sounds/vo/kelvin/kelvin_select_01.vsnd_c", False),
    ]
    for rel, also_dec in extra_files:
        raw_p = os.path.join(config.RAW_DIR, rel.replace("/", os.sep))
        if not os.path.isfile(raw_p):
            os.makedirs(os.path.dirname(raw_p), exist_ok=True)
            subprocess.run([config.S2V_CLI, "-i", vpk, "-f", rel, "-o", config.RAW_DIR], check=True)
        if also_dec:
            dec_p = os.path.join(config.DEC_DIR, rel.replace("/", os.sep).replace(".vtex_c", ".png"))
            if not os.path.isfile(dec_p):
                os.makedirs(os.path.dirname(dec_p), exist_ok=True)
                subprocess.run([config.S2V_CLI, "-i", vpk, "-f", rel, "-o", config.DEC_DIR, "-d"], check=True)

    # Vanilla files the ability build also reads (sprite-sheet templates, the path's icicle material and its texture,
    # decompiled for its alpha). Fetched when missing; a missing one is reported, not fatal, here.
    optional_files = [
        ("materials/particle/snowflake/snowflake_color.vtex_c", False),
        ("materials/models/statuseffects/colorwarp_frosty_effigy_dire.vtex_c", False),
        ("models/abilities/materials/ice_path_icicle.vmat_c", False),
        ("models/abilities/materials/ice_path_color_png_8a9655eb.vtex_c", True),
    ]
    for rel, also_dec in optional_files:
        raw_p = os.path.join(config.RAW_DIR, rel.replace("/", os.sep))
        if not os.path.isfile(raw_p):
            os.makedirs(os.path.dirname(raw_p), exist_ok=True)
            subprocess.run([config.S2V_CLI, "-i", vpk, "-f", rel, "-o", config.RAW_DIR])
        if not os.path.isfile(raw_p):
            print(f"[WARN] nao achei {rel} no jogo")
            continue
        if also_dec:
            dec_p = os.path.join(config.DEC_DIR, rel.replace("/", os.sep).replace(".vtex_c", ".png"))
            if not os.path.isfile(dec_p):
                os.makedirs(os.path.dirname(dec_p), exist_ok=True)
                subprocess.run([config.S2V_CLI, "-i", vpk, "-f", rel, "-o", config.DEC_DIR, "-d"])

    vanilla_glb = os.path.join(config.UV_DIR, "kelvin_mats.glb")
    if not os.path.isfile(vanilla_glb):
        os.makedirs(config.UV_DIR, exist_ok=True)
        subprocess.run(
            [
                config.S2V_CLI,
                "-i",
                os.path.join(config.RAW_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c"),
                "-o",
                vanilla_glb,
                "--gltf_export_format",
                "glb",
                "--gltf_export_materials",
                "--game",
                citadel_dir,
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate the Homem Manga (Kelvin) Deadlock mod.")
    parser.add_argument("--skip-extract", action="store_true", help="Skip extracting vanilla assets from pak01_dir.vpk")
    parser.add_argument("--skip-face", action="store_true",
                        help="Skip Biris's face, hair and mustache (build_biris_face_b.py, build_biris_hair.py)")
    args = parser.parse_args()

    citadel_dir = check_prerequisites()

    if not args.skip_extract and not os.path.isdir(os.path.join(config.RAW_DIR, "models", "heroes_staging")):
        run_step("extract_kelvin.py")
    ensure_extra_vanilla_assets(citadel_dir)

    if not args.skip_face:
        # Face B ("Bigodao"): head sculpt and skin/eye textures, no photos needed; rewrites kelvin.vmdl_c from vanilla
        run_step("build_biris_face_b.py")
    else:
        # Kelvin's own head: drop the face textures of an earlier build so pack_character.py does not pack them
        # (they hold the hair's texture patches, which would show on the bald head)
        for fn in ("kelvin_1001_color_biris.png", "kelvin_1001_color_biris_rgb.png", "kelvin_1001_normal_biris.png",
                   "kelvin_1001_ao_biris.png", "kelvin_1004_color_hazel.png"):
            path = os.path.join(config.TEX_DIR, fn)
            if os.path.isfile(path):
                os.remove(path)
                print("[INFO] --skip-face: removed", path)
        model = os.path.join(config.BUILD_DIR, "models", "heroes_staging", "kelvin_v2", "kelvin.vmdl_c")
        if os.path.isfile(model):
            os.remove(model)  # the gun and mango steps start again from the vanilla model

    # Pinocchio gun: nose, twigs, leaves and mangoes added to kelvin.vmdl_c (after the face, which rewrites the model)
    run_step("build_pinocchio_gun.py")
    # Giant mango backpack: the log and everything on the back swapped for one big mango
    run_step("build_mango_pack.py")
    if not args.skip_face:
        # Pompadour and waxed handlebar mustache (after the mango, which needs the vanilla vertex count)
        run_step("build_biris_hair.py")
    run_step("build_outfit_textures.py")
    run_step("pack_character.py")
    run_step("build_abilities.py")
    run_step("build_ui.py")
    run_step("experiment_hero_select_2d.py", "--into-build")
    run_step("build_vo.py")
    run_step("package_and_validate.py")

    print("\nBuild complete! Outputs in dist/:")
    print("  - dist/Homem_Manga_Kelvin_DMM.zip")
    print("  - dist/pak99_dir.vpk")


if __name__ == "__main__":
    main()
