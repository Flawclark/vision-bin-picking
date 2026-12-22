"""Download the Franka Emika Panda model (arm + gripper) from MuJoCo Menagerie.

Usage:
    python setup/download_panda.py --out assets
Creates assets/franka_emika_panda/panda.xml and its meshes (~33 MB). Licence: Apache-2.0.
"""
import argparse
import re
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda"


def fetch(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
        f.write(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets")
    a = ap.parse_args()
    root = Path(a.out) / "franka_emika_panda"
    fetch(f"{RAW}/panda.xml", root / "panda.xml")
    fetch(f"{RAW}/LICENSE", root / "LICENSE")
    files = sorted(set(re.findall(r'file="([^"]+)"', (root / "panda.xml").read_text())))
    for i, f in enumerate(files, 1):
        fetch(f"{RAW}/assets/{f}", root / "assets" / f)
        print(f"\r{i}/{len(files)} {f:40s}", end="", flush=True)
    print(f"\nPanda model ready in {root.resolve()}")


if __name__ == "__main__":
    main()
