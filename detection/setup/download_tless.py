"""Step 1: download the T-LESS CAD models (30 textureless industrial parts) from the BOP benchmark.

Run:  python setup/download_tless.py --out data/bop

Real test photos (for measuring the sim-to-real gap):
      python setup/download_tless.py --out data/bop --test
      -> data/bop/tless/test_primesense/<scene>/rgb, scene_gt.json, ...

Result: data/bop/tless/models_cad/obj_000001.ply ... obj_000030.ply (+ models_eval, models_reconst)
Source: https://bop.felk.cvut.cz/datasets  (files are hosted on Hugging Face)
"""
import argparse
import os
import shutil
import urllib.request
import zipfile

BASE = "https://huggingface.co/datasets/bop-benchmark/tless/resolve/main/"
FILES = ["tless_models.zip"]  # ~CAD + reconstructed meshes of the 30 parts


def download(url, dst):
    if os.path.exists(dst):
        print(f"already downloaded: {dst}")
        return

    def hook(blocks, block_size, total):
        if total > 0:
            pct = min(100, blocks * block_size * 100 // total)
            print(f"\r  {os.path.basename(dst)}: {pct}%", end="")

    urllib.request.urlretrieve(url, dst + ".part", reporthook=hook)
    os.replace(dst + ".part", dst)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bop", help="BOP parent folder")
    ap.add_argument("--test", action="store_true",
                    help="also download the REAL T-LESS test photos (tless_test_primesense_bop19.zip, large)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for name in FILES + (["tless_test_primesense_bop19.zip"] if args.test else []):
        zpath = os.path.join(args.out, name)
        download(BASE + name, zpath)
        target = os.path.join(args.out, "tless")
        print(f"extracting {name} -> {target}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
        # Some archives contain an extra top-level "tless/" folder: flatten it.
        nested = os.path.join(target, "tless")
        if os.path.isdir(nested):
            for item in os.listdir(nested):
                shutil.move(os.path.join(nested, item), os.path.join(target, item))
            os.rmdir(nested)

    models = os.path.join(args.out, "tless", "models_cad")
    n = len([f for f in os.listdir(models) if f.endswith(".ply")]) if os.path.isdir(models) else 0
    print(f"\nFound {n} CAD models in {models}" if n else
          f"\nCould not find {models}. Check the folder layout: it must be <out>/tless/models_cad/obj_*.ply")


if __name__ == "__main__":
    main()
