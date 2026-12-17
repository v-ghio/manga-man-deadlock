"""Compile Portuguese Homem Manga / Biris MP3 voice lines into Source 2 .vsnd_c files.

Reads MP3s from assets/vo/, compiles each into a valid Source 2 Sound (Version 5, MP3)
.vsnd_c using a vanilla Kelvin .vsnd_c template, and mirrors recorded variations in
round-robin across any remaining slots in the same voice group so original English
lines never leak through.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import kv3_tool

VO_DIR = os.path.join(config.ASSETS_DIR, "vo")
TEMPLATE_REL = "sounds/vo/kelvin/kelvin_select_01.vsnd_c"

BITRATES_V1_L3 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0]
SAMPLERATES_V1 = [44100, 48000, 32000, 0]


def strip_mp3_and_measure(raw: bytes) -> tuple[bytes, int, int, int, float]:
    """Strip ID3v2/ID3v1 tags and measure MPEG-1 Layer III sample rate, channels, samples, duration."""
    pos = 0
    if raw[:3] == b"ID3" and len(raw) >= 10:
        sz = (
            ((raw[6] & 0x7F) << 21)
            | ((raw[7] & 0x7F) << 14)
            | ((raw[8] & 0x7F) << 7)
            | (raw[9] & 0x7F)
        )
        pos = 10 + sz

    end = len(raw)
    if end - pos >= 128 and raw[end - 128 : end - 125] == b"TAG":
        end -= 128

    while pos + 4 <= end:
        if raw[pos] == 0xFF and (raw[pos + 1] & 0xE0) == 0xE0:
            break
        pos += 1

    mp3 = raw[pos:end]
    i = 0
    frames = 0
    sr = 44100
    ch = 1
    while i + 4 <= len(mp3):
        b0, b1, b2, b3 = mp3[i], mp3[i + 1], mp3[i + 2], mp3[i + 3]
        if b0 != 0xFF or (b1 & 0xE0) != 0xE0:
            i += 1
            continue
        ver = (b1 >> 3) & 3
        layer = (b1 >> 1) & 3
        br_idx = (b2 >> 4) & 0xF
        sr_idx = (b2 >> 2) & 3
        pad = (b2 >> 1) & 1
        mode = (b3 >> 6) & 3
        if ver != 3 or layer != 1 or br_idx in (0, 15) or sr_idx == 3:
            i += 1
            continue
        sr = SAMPLERATES_V1[sr_idx]
        ch = 1 if mode == 3 else 2
        br = BITRATES_V1_L3[br_idx] * 1000
        flen = (144 * br) // sr + pad
        if flen <= 0 or i + flen > len(mp3):
            break
        frames += 1
        i += flen

    if frames == 0:
        raise ValueError("No valid MPEG-1 Layer III frames found in MP3")

    samples = frames * 1152
    duration = samples / float(sr)
    return mp3, sr, ch, samples, duration


def compile_mp3_to_vsnd(tpl_data: bytes, mp3_raw: bytes) -> bytes:
    """Wrap raw MP3 bytes inside a Source 2 Version 5 Sound (.vsnd_c) container."""
    mp3_bytes, sr, ch, samples, dur = strip_mp3_and_measure(mp3_raw)
    hver, rver, blocks = kv3_tool.parse_resource(tpl_data)
    new_blocks: list[tuple[str, bytes]] = []
    for btype, bbytes in blocks:
        if btype == "CTRL":
            fmt_guid, _comp, _ver, root = kv3_tool.decode_kv3(bbytes)
            vs = root.value["m_vSound"].value
            vs["m_nRate"].value = sr
            vs["m_nChannels"].value = ch
            vs["m_nSampleCount"].value = samples
            vs["m_flDuration"].value = dur
            vs["m_nStreamingSize"].value = len(mp3_bytes)
            if "m_pEnvelopeAnalyzer" in root.value:
                curve = root.value["m_pEnvelopeAnalyzer"].value["m_curve"].value
                old_max = float(curve["m_vDomainMaxs"].value[0].value) or 1.0
                scale = dur / old_max
                curve["m_vDomainMaxs"].value[0].value = dur
                for pt in curve["m_spline"].value:
                    pt.value["x"].value = float(pt.value["x"].value) * scale
            new_ctrl = kv3_tool.encode_kv3_v5(fmt_guid, root)
            new_blocks.append((btype, new_ctrl))
        else:
            new_blocks.append((btype, bbytes))
    res_bytes = kv3_tool.build_resource(hver, rver, new_blocks)
    return res_bytes + mp3_bytes


def get_kelvin_vpk_vo_map() -> dict[str, str]:
    """Return {stem: 'sounds/vo/kelvin/...vsnd_c'} for all vanilla Kelvin VO files in pak01_dir.vpk."""
    citadel_dir = config.find_deadlock_citadel_dir(required=True)
    vpk = os.path.join(citadel_dir, "pak01_dir.vpk")
    out = subprocess.check_output(
        [config.S2V_CLI, "-i", vpk, "--vpk_list"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    vpk_map: dict[str, str] = {}
    for line in out.splitlines():
        path = line.strip().split(" ")[0]
        if path.startswith("sounds/vo/kelvin/") and path.endswith(".vsnd_c"):
            stem = path.rsplit("/", 1)[-1][:-7]
            vpk_map[stem] = path
    return vpk_map


def group_key(stem: str) -> str:
    """Group numbered/alt variations together, keeping enemy Ult (power4_10) separate."""
    if stem == "kelvin_use_power4_10":
        return "kelvin_use_power4_enemy"
    return re.sub(r"(_\d+(_alt\d*)?|_alt\d*)$", "", stem)


def main() -> None:
    if not os.path.isdir(VO_DIR):
        print(f"[INFO] No voice lines directory at {VO_DIR}; skipping VO build.")
        return

    mp3_files = sorted(f for f in os.listdir(VO_DIR) if f.lower().endswith(".mp3"))
    if not mp3_files:
        print(f"[INFO] No .mp3 files found in {VO_DIR}; skipping VO build.")
        return

    tpl_path = os.path.join(config.RAW_DIR, TEMPLATE_REL.replace("/", os.sep))
    if not os.path.isfile(tpl_path):
        citadel_dir = config.find_deadlock_citadel_dir(required=True)
        vpk = os.path.join(citadel_dir, "pak01_dir.vpk")
        os.makedirs(os.path.dirname(tpl_path), exist_ok=True)
        subprocess.run(
            [config.S2V_CLI, "-i", vpk, "-f", TEMPLATE_REL, "-o", config.RAW_DIR],
            check=True,
        )
    tpl_data = open(tpl_path, "rb").read()

    vpk_map = get_kelvin_vpk_vo_map()
    vpk_groups: dict[str, list[str]] = defaultdict(list)
    for stem in sorted(vpk_map.keys()):
        vpk_groups[group_key(stem)].append(stem)

    compiled_cache: dict[str, bytes] = {}
    recorded_groups: dict[str, list[str]] = defaultdict(list)
    skipped: list[str] = []

    for fn in mp3_files:
        stem = fn[:-4]
        if stem not in vpk_map:
            skipped.append(fn)
            continue
        raw_mp3 = open(os.path.join(VO_DIR, fn), "rb").read()
        vsnd_bytes = compile_mp3_to_vsnd(tpl_data, raw_mp3)
        compiled_cache[stem] = vsnd_bytes
        recorded_groups[group_key(stem)].append(stem)

        out_path = os.path.join(config.BUILD_DIR, vpk_map[stem].replace("/", os.sep))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(vsnd_bytes)

    mirrored_count = 0
    for gk, srcs in sorted(recorded_groups.items()):
        targets = vpk_groups.get(gk, [])
        missing = [t for t in targets if t not in compiled_cache]
        for idx, target_stem in enumerate(missing):
            src_stem = srcs[idx % len(srcs)]
            out_path = os.path.join(config.BUILD_DIR, vpk_map[target_stem].replace("/", os.sep))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(compiled_cache[src_stem])
            mirrored_count += 1

    print(
        f"Compiled {len(compiled_cache)} recorded VO lines + mirrored {mirrored_count} "
        f"remaining slots = {len(compiled_cache) + mirrored_count} .vsnd_c files!"
    )
    if skipped:
        print(f"[WARN] Skipped {len(skipped)} files not matching any Kelvin VPK VO: {skipped[:10]}")


if __name__ == "__main__":
    main()
