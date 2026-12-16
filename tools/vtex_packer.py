"""Pack PNG/RGBA images into Source 2 compiled .vtex_c files using a template .vtex_c."""

import os
import struct
import subprocess
import tempfile
import numpy as np
from PIL import Image

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
TEXCONV_EXE = os.path.join(TOOLS_DIR, "texconv.exe")


def parse_vtex_header(data: bytes) -> dict:
    """Parse Resource2 header and VTexHeader_t from a .vtex_c byte buffer."""
    fsize, hver, rver, boff, bcnt = struct.unpack_from("<IHHII", data, 0)
    pos = 8 + boff
    data_off = None
    data_size = None
    for _ in range(bcnt):
        btype = data[pos : pos + 4].decode("ascii", "replace")
        brel, bsize = struct.unpack_from("<II", data, pos + 4)
        babs = pos + 4 + brel
        if btype == "DATA":
            data_off = babs
            data_size = bsize
            break
        pos += 12
    if data_off is None:
        raise ValueError("No DATA block in template .vtex_c")

    ver, flags = struct.unpack_from("<HH", data, data_off)
    refl = struct.unpack_from("<4f", data, data_off + 4)
    w, h, dep, fmt, mips, pm0, ex_off, ex_cnt = struct.unpack_from("<HHHBBIII", data, data_off + 20)
    return {
        "file_size": fsize,
        "data_off": data_off,
        "data_size": data_size,
        "version": ver,
        "flags": flags,
        "reflectivity": refl,
        "width": w,
        "height": h,
        "depth": dep,
        "format": fmt,
        "num_mips": mips,
        "picmip0": pm0,
        "extra_off": ex_off,
        "extra_cnt": ex_cnt,
    }


def compute_reflectivity(img: Image.Image) -> tuple[float, float, float, float]:
    """Compute average linear RGB + alpha reflectivity for VTexHeader_t."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb_lin = np.power(arr[..., :3], 2.2)
    return (
        float(rgb_lin[..., 0].mean()),
        float(rgb_lin[..., 1].mean()),
        float(rgb_lin[..., 2].mean()),
        float(arr[..., 3].mean()),
    )


def encode_bc_mips(img: Image.Image, num_mips: int, fmt_flag: str, bytes_per_block: int) -> bytes:
    """Use Microsoft texconv.exe to encode BC4/BC7 mips and return smallest-mip-first bytes."""
    w, h = img.size
    with tempfile.TemporaryDirectory() as tmp:
        src_png = os.path.join(tmp, "input.png")
        img.convert("RGBA").save(src_png)
        cmd = [
            TEXCONV_EXE,
            *(["-srgbi"] if fmt_flag == "BC7_UNORM_SRGB" else []),
            "-f", fmt_flag,
            "-m", str(num_mips),
            "-sepalpha",
            "-nologo",
            "-y",
            "-o", tmp,
            src_png,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"texconv failed: {res.stdout}\n{res.stderr}")
        dds_path = os.path.join(tmp, "input.dds")
        dds = open(dds_path, "rb").read()

    # Check DX10 extended DDS header (magic 'DDS ' + 124-byte header + 20-byte DX10 header = 148 bytes)
    if dds[:4] != b"DDS ":
        raise RuntimeError("Invalid DDS output from texconv")
    fourcc = dds[84:88]
    hdr_len = 148 if fourcc == b"DX10" else 128
    payload = dds[hdr_len:]

    # Split DDS mip chain (largest-first in DDS) and reverse to smallest-first for VTEX
    mips_data = []
    offset = 0
    mw, mh = w, h
    for _ in range(num_mips):
        bw = max(1, (mw + 3) // 4)
        bh = max(1, (mh + 3) // 4)
        sz = bw * bh * bytes_per_block
        mips_data.append(payload[offset : offset + sz])
        offset += sz
        mw = max(1, mw // 2)
        mh = max(1, mh // 2)

    if offset != len(payload):
        raise RuntimeError(f"{fmt_flag} mip size mismatch: parsed {offset} vs DDS payload {len(payload)}")

    return b"".join(reversed(mips_data))


def encode_bc7_mips(img: Image.Image, num_mips: int, srgb: bool = True) -> bytes:
    """Use Microsoft texconv.exe to encode BC7 mips and return smallest-mip-first bytes."""
    return encode_bc_mips(img, num_mips, "BC7_UNORM_SRGB" if srgb else "BC7_UNORM", 16)


def encode_bgra8888_mips(img: Image.Image, num_mips: int) -> bytes:
    """Encode BGRA8888 (fmt=28) mips in smallest-mip-first order."""
    w, h = img.size
    base = img.convert("RGBA")
    mips_data = []
    mw, mh = w, h
    for lvl in range(num_mips):
        cur = base if lvl == 0 else base.resize((mw, mh), Image.Resampling.LANCZOS)
        arr = np.asarray(cur, dtype=np.uint8)
        bgra = arr[..., [2, 1, 0, 3]].tobytes()
        mips_data.append(bgra)
        mw = max(1, mw // 2)
        mh = max(1, mh // 2)
    return b"".join(reversed(mips_data))


def pack_vtex(template_bytes: bytes, img: Image.Image, srgb: bool = True) -> bytes:
    """Create a compiled .vtex_c matching template_bytes's format and dimensions."""
    info = parse_vtex_header(template_bytes)
    w, h = info["width"], info["height"]
    fmt = info["format"]
    mips = info["num_mips"]

    if img.size != (w, h):
        # Resize RGB and Alpha separately so Pillow LANCZOS never premultiplies RGB by Metalness Alpha=0
        rgba = img.convert("RGBA")
        r_ch, g_ch, b_ch, a_ch = rgba.split()
        rgb_rs = Image.merge("RGB", (r_ch, g_ch, b_ch)).resize((w, h), Image.Resampling.LANCZOS)
        a_rs = a_ch.resize((w, h), Image.Resampling.LANCZOS)
        img = Image.merge("RGBA", (*rgb_rs.split(), a_rs))

    header = bytearray(template_bytes[: info["file_size"]])

    # Update reflectivity (4 floats at data_off + 4)
    refl = compute_reflectivity(img)
    struct.pack_into("<4f", header, info["data_off"] + 4, *refl)

    # Clear compressed mip extra block if present (we always write uncompressed mips in payload)
    # Note: for 4x4 BC7 templates with extra_cnt==2 (type 0x3 compressed mip size), check if payload is uncompressed
    # Preserve non-compressed extra blocks (e.g. 0x1 FALLBACK_BITS, 0x2 SHEET) and drop only trailing 0x3 COMPRESSED_MIP_SIZE
    if info["extra_cnt"] > 1:
        ep = info["data_off"] + 32 + info["extra_off"]
        keep_cnt = info["extra_cnt"]
        while keep_cnt > 1:
            et = struct.unpack_from("<I", header, ep + (keep_cnt - 1) * 12)[0]
            if et == 0x3:
                keep_cnt -= 1
            else:
                break
        struct.pack_into("<I", header, info["data_off"] + 36, keep_cnt)

    if fmt == 20:  # BC7
        tex_bytes = encode_bc7_mips(img, mips, srgb=srgb)
    elif fmt == 27:  # BC4 (single-channel grayscale linear, e.g. AO)
        tex_bytes = encode_bc_mips(img, mips, "BC4_UNORM", 8)
    elif fmt == 28:  # BGRA8888
        tex_bytes = encode_bgra8888_mips(img, mips)
    elif fmt == 4:  # RGBA8888
        w0, h0 = w, h
        base = img.convert("RGBA")
        parts = []
        for lvl in range(mips):
            cur = base if lvl == 0 else base.resize((w0, h0), Image.Resampling.LANCZOS)
            parts.append(cur.tobytes())
            w0 = max(1, w0 // 2)
            h0 = max(1, h0 // 2)
        tex_bytes = b"".join(reversed(parts))
    else:
        raise NotImplementedError(f"Unsupported VTEX format: {fmt}")

    return bytes(header) + tex_bytes


def pack_vtex_file(template_vtex_path: str, img_or_path, out_vtex_path: str, srgb: bool = True) -> None:
    """Load template .vtex_c and image (path or PIL.Image), pack, and write to out_vtex_path."""
    with open(template_vtex_path, "rb") as f:
        tpl = f.read()
    img = Image.open(img_or_path) if isinstance(img_or_path, str) else img_or_path
    out = pack_vtex(tpl, img, srgb=srgb)
    os.makedirs(os.path.dirname(out_vtex_path), exist_ok=True)
    with open(out_vtex_path, "wb") as f:
        f.write(out)
