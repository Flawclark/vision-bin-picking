"""Convert part meshes into STL files (metres) that MuJoCo can load.

T-LESS:   python scripts/05_prepare_sim_parts.py --tless ../data/bop/tless --obj_ids 1 5 11 19 25 29
Own CAD:  python scripts/05_prepare_sim_parts.py --custom ../bin_picking_phase1/custom_parts
Demo:     python scripts/05_prepare_sim_parts.py --demo     (simple shapes, no download needed)

Writes <out>/obj_XXXXXX.stl and <out>/parts.json. The mesh origin is kept, so poses stay
consistent with the BOP ground truth used in Phase 1.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh


def save(mesh, oid, name, out, parts):
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    f = out / f"obj_{oid:06d}.stl"
    mesh.export(f)
    ext = mesh.bounding_box.extents
    parts.append({"id": oid, "name": name, "file": f.name, "extents_m": [round(float(e), 4) for e in ext]})
    print(f"obj {oid:2d} {name:12s} extents (mm): {np.round(ext * 1000, 1)}  faces: {len(mesh.faces)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tless", help="folder that contains models_cad/ (from Phase 1 download)")
    ap.add_argument("--models", default="models_cad")
    ap.add_argument("--obj_ids", type=int, nargs="+", default=[1, 5, 11, 19, 25, 29])
    ap.add_argument("--custom", help="folder with parts.json + PLY in metres from script 00")
    ap.add_argument("--demo", action="store_true", help="make simple stand-in parts")
    ap.add_argument("--out", default="sim_parts")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []

    if a.tless:
        for oid in a.obj_ids:
            p = Path(a.tless) / a.models / f"obj_{oid:06d}.ply"
            m = trimesh.load(p, force="mesh")
            m.apply_scale(0.001)  # BOP models are in mm
            save(m, oid, f"part_{oid:02d}", out, parts)
    elif a.custom:
        meta = json.loads((Path(a.custom) / "parts.json").read_text())  # {"1": "obj_000001.ply", ...}
        for sid, fname in meta.items():
            m = trimesh.load(Path(a.custom) / fname, force="mesh")
            save(m, int(sid), f"part_{int(sid):02d}", out, parts)
    elif a.demo:
        shapes = {
            1: trimesh.creation.box((0.050, 0.030, 0.025)),
            5: trimesh.creation.cylinder(radius=0.018, height=0.045),
            11: trimesh.creation.box((0.060, 0.035, 0.020)),
            19: trimesh.creation.capsule(radius=0.014, height=0.040),
            25: trimesh.creation.cylinder(radius=0.025, height=0.030),
            29: trimesh.creation.box((0.040, 0.040, 0.030)),
        }
        for oid in a.obj_ids:
            save(shapes.get(oid, trimesh.creation.box((0.04, 0.03, 0.03))), oid, f"part_{oid:02d}", out, parts)
    else:
        ap.error("give --tless, --custom or --demo")

    (out / "parts.json").write_text(json.dumps({"units": "m", "parts": parts}, indent=2))
    print(f"wrote {len(parts)} parts to {out.resolve()}")


if __name__ == "__main__":
    main()
