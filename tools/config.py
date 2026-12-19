"""Shared portable path resolution and Deadlock auto-detection for all mod build scripts."""

import os
import re

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOLS_DIR)
BASE_DIR = REPO_ROOT

ASSETS_DIR = os.path.join(REPO_ROOT, "assets")
RAW_DIR = os.path.join(REPO_ROOT, "extracted", "raw")
DEC_DIR = os.path.join(REPO_ROOT, "extracted", "decompiled")
WORK_DIR = os.path.join(REPO_ROOT, "work")
TEX_DIR = os.path.join(WORK_DIR, "textures")
UV_DIR = os.path.join(WORK_DIR, "uvs")
REF_DIR = os.path.join(WORK_DIR, "refs")
PREV_DIR = os.path.join(WORK_DIR, "previews")
VAL_DIR = os.path.join(WORK_DIR, "validate_vpk")
BUILD_DIR = os.path.join(REPO_ROOT, "build")
DIST_DIR = os.path.join(REPO_ROOT, "dist")

# Skill 2 (Ice Path) floor: "casca" (ripe mango skin with the 7K sticker) or "galho" (the bark of an old mango branch)
SKILL2_FLOOR = "galho"

S2V_CLI = os.path.join(TOOLS_DIR, "Source2Viewer-CLI.exe")
TEXCONV_EXE = os.path.join(TOOLS_DIR, "texconv.exe")


def _normalize_citadel_dir(path: str) -> str | None:
    if not path:
        return None
    p = os.path.normpath(path.strip().strip('"'))
    candidates = [
        p,
        os.path.join(p, "game", "citadel"),
        os.path.join(p, "citadel"),
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "pak01_dir.vpk")):
            return c
    return None


def find_deadlock_citadel_dir(required: bool = True) -> str:
    """Locate Deadlock's game/citadel folder via DEADLOCK_DIR env var or Steam library auto-detection."""
    env_dir = _normalize_citadel_dir(os.environ.get("DEADLOCK_DIR", ""))
    if env_dir:
        return env_dir

    steam_roots = [
        r"C:\Program Files (x86)\Steam",
        r"C:\Program Files\Steam",
    ]
    candidates = []
    for sr in steam_roots:
        candidates.append(os.path.join(sr, "steamapps", "common", "Deadlock", "game", "citadel"))
        vdf = os.path.join(sr, "steamapps", "libraryfolders.vdf")
        if os.path.isfile(vdf):
            try:
                txt = open(vdf, encoding="utf-8", errors="ignore").read()
                for m in re.findall(r'"path"\s+"([^"]+)"', txt):
                    lib = m.replace("\\\\", "\\")
                    candidates.append(os.path.join(lib, "steamapps", "common", "Deadlock", "game", "citadel"))
            except OSError:
                pass

    for drive in "CDEFGHIJ":
        candidates.append(rf"{drive}:\SteamLibrary\steamapps\common\Deadlock\game\citadel")
        candidates.append(rf"{drive}:\Games\Steam\steamapps\common\Deadlock\game\citadel")

    for c in candidates:
        found = _normalize_citadel_dir(c)
        if found:
            return found

    if required:
        raise FileNotFoundError(
            "Could not auto-detect Deadlock installation (pak01_dir.vpk).\n"
            "Set the DEADLOCK_DIR environment variable to your Deadlock folder, e.g.:\n"
            '  $env:DEADLOCK_DIR = "C:\\Program Files (x86)\\Steam\\steamapps\\common\\Deadlock"'
        )
    return ""


def get_deadlock_vpk_dir() -> str:
    return os.path.join(find_deadlock_citadel_dir(required=True), "pak01_dir.vpk")
