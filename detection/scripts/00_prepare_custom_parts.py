"""Optional: use your OWN parts (designed in Siemens NX) instead of T-LESS.

In NX: File > Export > STL (units: mm), one file per part, into a folder, e.g. my_parts/bracket.stl
Run:
    python scripts/00_prepare_custom_parts.py --stl_dir my_parts --out data/custom_parts

Output: PLY meshes in METRES, centred on their bounding box, plus parts.json {id: file}.
Ids are assigned 1, 2, 3 ... in alphabetical order of the file names.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl_dir", required=True)
    ap.add_argument("--out", default="data/custom_parts")
    ap.add_argument("--unit", default="mm", choices=["mm", "m"], help="unit the STL files were exported in")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.stl_dir).iterdir() if p.suffix.lower() in (".stl", ".obj", ".ply"))
    if not files:
        raise SystemExit(f"no .stl/.obj/.ply files in {args.stl_dir}")

    parts = {}
    for i, f in enumerate(files, start=1):
        mesh = trimesh.load(f, force="mesh")
        if args.unit == "mm":
            mesh.apply_scale(0.001)
        mesh.apply_translation(-mesh.bounds.mean(axis=0))  # object frame at bbox centre
        name = f"obj_{i:06d}.ply"
        mesh.export(out / name)
        parts[str(i)] = name
        size_mm = np.round(mesh.extents * 1000, 1)
        print(f"id {i}: {f.name} -> {name}  size {size_mm} mm, watertight={mesh.is_watertight}")
        if mesh.extents.max() > 0.3:
            print("   warning: larger than 300 mm, will not fit nicely in the 400x300 mm bin")

    (out / "parts.json").write_text(json.dumps(parts, indent=2))
    print(f"\nwrote {len(parts)} parts to {out}")


if __name__ == "__main__":
    main()
