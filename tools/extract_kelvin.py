"""Extract all Kelvin assets from Deadlock pak01_dir.vpk and decompile them via Source2Viewer-CLI."""

import os
import struct
import subprocess
import sys

VPK_DIR = r"H:\SteamLibrary\steamapps\common\Deadlock\game\citadel\pak01_dir.vpk"
VPK_BASE = r"H:\SteamLibrary\steamapps\common\Deadlock\game\citadel\pak01"
BASE_DIR = r"e:\Scripts e Ferramentas\Manga-man"
RAW_DIR = os.path.join(BASE_DIR, "extracted", "raw")
DEC_DIR = os.path.join(BASE_DIR, "extracted", "decompiled")
S2V_CLI = os.path.join(BASE_DIR, "tools", "Source2Viewer-CLI.exe")


def read_vpk_index(path: str) -> dict:
    """Parse VPK directory index into a dict of relpath -> metadata."""
    idx = {}
    with open(path, "rb") as f:
        sig, ver, tree_size = struct.unpack("<III", f.read(12))
        hdr_size = 12 + (16 if ver == 2 else 0)
        if ver == 2:
            f.read(16)

        def read_str() -> str:
            b = bytearray()
            while True:
                c = f.read(1)
                if not c or c == b"\x00":
                    break
                b.extend(c)
            return b.decode("utf-8", "replace")

        while True:
            ext = read_str()
            if not ext:
                break
            while True:
                folder = read_str()
                if not folder:
                    break
                while True:
                    name = read_str()
                    if not name:
                        break
                    crc, preload, arch_idx, offset, length, term = struct.unpack("<IHHIIH", f.read(18))
                    pdata = f.read(preload) if preload else b""
                    full = ("" if folder == " " else folder + "/") + name + "." + ext
                    idx[full] = (arch_idx, offset, length, pdata, hdr_size + tree_size)
    return idx


def extract_bytes(idx: dict, relpath: str) -> bytes:
    """Extract raw bytes of a VPK entry."""
    arch_idx, offset, length, pdata, data_start = idx[relpath]
    if length == 0:
        return pdata
    if arch_idx == 0x7FFF:
        with open(VPK_DIR, "rb") as f:
            f.seek(data_start + offset)
            return pdata + f.read(length)
    arch = f"{VPK_BASE}_{arch_idx:03d}.vpk"
    with open(arch, "rb") as f:
        f.seek(offset)
        return pdata + f.read(length)


def select_targets(idx: dict) -> list[str]:
    """Select all Kelvin visual, material, model, particle, and UI files."""
    explicit = [
        # Models
        "models/heroes_staging/kelvin_v2/kelvin.vmdl_c",
        "models/abilities/kelvin_fx_bomb_model.vmdl_c",
        "models/heroes_staging/kelvin/kelvin_bomb_fxgeo.vmdl_c",
        "models/abilities/kelvin_ice_projectile_model.vmdl_c",
        "models/abilities/kelvin_ice_beam_shield.vmdl_c",
        "models/props_gameplay/ice_path_body.vmdl_c",
        "models/particle/aligned_sphere_fx_model.vmdl_c",
        # Shared ability materials & textures referenced by Kelvin abilities
        "models/abilities/materials/ice_path.vmat_c",
        "models/abilities/materials/ice_path_color_png_5abfa2f6.vtex_c",
        "models/abilities/materials/ice_path_normal_png_61af9252.vtex_c",
        "models/abilities/materials/ice_path_vmat_g_tselfillummask_73100e5a.vtex_c",
        "models/abilities/materials/ice_dome.vmat_c",
        "models/abilities/materials/ice_dome_color_psd_3a38e562.vtex_c",
        "models/abilities/materials/ice_dome_normal_psd_99c23476.vtex_c",
        "models/abilities/materials/ice_dome_rough_psd_be31a7c5.vtex_c",
        "models/abilities/materials/ice_dome_vmat_g_tambientocclusion_9782fd5c.vtex_c",
        "materials/particle/ground/ground_frost_projected_psd_6ed4c641.vtex_c",
        "materials/particle/ice_surface_color_psd_a64f473d.vtex_c",
        "materials/particle/beam_energy_01.vtex_c",
        "materials/particle/pool_01_trans_tga_1f5c97d0.vtex_c",
        "materials/models/particle/rock_energy_detail_psd_ece4aec9.vtex_c",
        "materials/particle/ground_darken_projected.vmat_c",
        "particles/status_fx/status_fx_kelvin_freeze.vpcf_c",
    ]
    selected = set()
    for p in explicit:
        if p in idx:
            selected.add(p)

    for p in idx:
        pl = p.lower()
        if pl.startswith(("models/heroes_staging/kelvin/", "models/heroes_staging/kelvin_explorer/")):
            selected.add(p)
        elif pl.startswith("materials/") and "kelvin" in pl:
            selected.add(p)
        elif pl.startswith("models/abilities/") and "kelvin" in pl:
            selected.add(p)
        elif pl.startswith(("particles/abilities/kelvin/", "particles/weapon_fx/kelvin/")):
            selected.add(p)
        elif pl.startswith("panorama/images/") and "kelvin" in pl and pl.endswith(".vtex_c"):
            selected.add(p)
    return sorted(selected)


def main() -> None:
    print("Indexing pak01_dir.vpk...")
    idx = read_vpk_index(VPK_DIR)
    targets = select_targets(idx)
    print(f"Extracting {len(targets)} Kelvin assets to {RAW_DIR}...")
    for rel in targets:
        out_path = os.path.join(RAW_DIR, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(extract_bytes(idx, rel))

    print("Decompiling extracted assets via Source2Viewer-CLI...")
    # Decompile textures, materials, particles, and models
    cmd = [
        S2V_CLI,
        "-i", RAW_DIR,
        "-o", DEC_DIR,
        "-d",
        "--gltf_export_format", "glb",
        "--recursive",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print("Source2Viewer-CLI exit:", res.returncode)
    if res.stdout:
        print(res.stdout[-1500:])
    if res.stderr:
        print("STDERR:", res.stderr[-1500:])


if __name__ == "__main__":
    main()
