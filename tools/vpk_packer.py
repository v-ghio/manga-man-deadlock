"""Pack a build directory into a Source 2 VPK archive and verify it via Source2Viewer-CLI."""

import os
import subprocess
import sys

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
S2V_CLI = os.path.join(TOOLS_DIR, "Source2Viewer-CLI.exe")


def pack_vpk(build_dir: str, out_vpk_path: str) -> None:
    """Pack build_dir into a single-file VPK at out_vpk_path and verify its checksums."""
    os.makedirs(os.path.dirname(out_vpk_path), exist_ok=True)
    if os.path.exists(out_vpk_path):
        os.remove(out_vpk_path)

    cmd = [
        S2V_CLI,
        "-i", build_dir,
        "--vpk_create", out_vpk_path,
        "-q",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"VPK pack failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")

    ver = subprocess.run([S2V_CLI, "-i", out_vpk_path, "--vpk_verify"], capture_output=True, text=True)
    if ver.returncode != 0:
        raise RuntimeError(f"VPK verify failed ({ver.returncode}):\n{ver.stdout}\n{ver.stderr}")

    size_mb = os.path.getsize(out_vpk_path) / (1024 * 1024)
    print(f"Packed & verified VPK: {out_vpk_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        pack_vpk(sys.argv[1], sys.argv[2])
