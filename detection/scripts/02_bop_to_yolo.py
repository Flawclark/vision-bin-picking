"""Step 3: convert BOP-format data into an Ultralytics YOLO dataset.

Works on data from 01_generate_bin_scenes.py AND on official BOP data
(for example tless_train_pbr, 50k ready-made synthetic images).

Run:
    python scripts/02_bop_to_yolo.py --bop_split data/synthetic/bop_data/tless/train_pbr --out data/yolo_tless
    python scripts/02_bop_to_yolo.py ... --task segment      # polygons for YOLO-seg (needed later for pose)

Split: whole scenes go to train or val (all views of one scene stay together),
so val images are never near-copies of train images.
"""
import argparse
import json
import os
import random
import shutil
from pathlib import Path

import cv2
import yaml
from tqdm import tqdm


def load_json(path):
    with open(path) as f:
        return json.load(f)


def mask_to_polygon(mask_path, w, h, eps_px=1.5):
    """Largest outer contour of a visible-mask PNG -> normalized YOLO polygon."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    contours, _ = cv2.findContours((mask > 127).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return [v for x, y in c for v in (x / w, y / h)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bop_split", required=True, help=".../train_pbr folder with 000000/, 000001/ chunks")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["detect", "segment"], default="detect")
    ap.add_argument("--obj_ids", type=int, nargs="*", default=None,
                    help="keep only these part ids (default: all ids found)")
    ap.add_argument("--views_per_scene", type=int, default=None,
                    help="images per scene, read from meta.json if present (official BOP PBR: one chunk = one group)")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--min_visib", type=float, default=0.15, help="skip parts that are less than 15%% visible")
    ap.add_argument("--min_px", type=int, default=100, help="skip tiny visible areas (pixels)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    split_dir = Path(args.bop_split).resolve()
    out = Path(args.out)
    chunks = sorted(d for d in split_dir.iterdir() if d.is_dir() and (d / "scene_gt.json").exists())
    if not chunks:
        raise SystemExit(f"No BOP chunks (folders with scene_gt.json) in {split_dir}")

    # meta.json is written by 01_generate_bin_scenes.py two levels above bop_data/
    meta_path = split_dir.parents[2] / "meta.json"
    views = args.views_per_scene
    if views is None and meta_path and meta_path.exists():
        views = load_json(meta_path)["views_per_scene"]

    # ---- pass 1: collect every image with its labels
    samples = []  # (group_key, image_path, [(obj_id, bbox, mask_path)], w, h)
    found_ids = set()
    for chunk in chunks:
        gt = load_json(chunk / "scene_gt.json")
        info = load_json(chunk / "scene_gt_info.json")
        for im_key in sorted(gt, key=int):
            im_id = int(im_key)
            rgb = next((chunk / "rgb" / f"{im_id:06d}{ext}" for ext in (".jpg", ".png")
                        if (chunk / "rgb" / f"{im_id:06d}{ext}").exists()), None)
            if rgb is None:
                continue
            objs = []
            for gt_idx, (g, inf) in enumerate(zip(gt[im_key], info[im_key])):
                found_ids.add(g["obj_id"])
                if inf["visib_fract"] < args.min_visib or inf["px_count_visib"] < args.min_px:
                    continue
                objs.append((g["obj_id"], inf["bbox_visib"], chunk / "mask_visib" / f"{im_id:06d}_{gt_idx:06d}.png"))
            group = (chunk.name, im_id // views) if views else (chunk.name,)
            samples.append((group, rgb, objs))

    keep_ids = sorted(args.obj_ids) if args.obj_ids else sorted(found_ids)
    id_to_cls = {oid: i for i, oid in enumerate(keep_ids)}

    # ---- split by scene group
    groups = sorted({s[0] for s in samples})
    random.Random(args.seed).shuffle(groups)
    n_val = max(1, round(len(groups) * args.val_frac)) if len(groups) > 1 else 0
    val_groups = set(groups[:n_val])

    if out.exists():
        shutil.rmtree(out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True)

    # ---- pass 2: write images + label files
    counts = {"train": 0, "val": 0}
    n_labels = 0
    for group, rgb, objs in tqdm(samples, desc="converting"):
        split = "val" if group in val_groups else "train"
        img = cv2.imread(str(rgb))
        h, w = img.shape[:2]
        name = f"{rgb.parent.parent.name}_{rgb.stem}"
        lines = []
        for obj_id, (x, y, bw, bh), mask_path in objs:
            if obj_id not in id_to_cls:
                continue
            cls = id_to_cls[obj_id]
            if args.task == "detect":
                cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            else:
                poly = mask_to_polygon(mask_path, w, h)
                if poly:
                    lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in poly))
        shutil.copy2(rgb, out / "images" / split / f"{name}{rgb.suffix}")
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[split] += 1
        n_labels += len(lines)

    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: f"part_{oid:02d}" for oid, i in id_to_cls.items()},
    }
    with open(out / "data.yaml", "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"\n{counts['train']} train / {counts['val']} val images, {n_labels} labels, "
          f"{len(keep_ids)} classes -> {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
