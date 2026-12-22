"""Validate a YOLO-seg model and save per-class box/mask mAP50 to a CSV (the console table is too long to paste).

    python scripts/val_per_class.py --weights runs/bin_picking/pbr30/weights/best.pt --data data/yolo_tless_real30/data.yaml --out real_pbr30.csv
"""
import argparse
import csv

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = YOLO(a.weights)
    r = m.val(data=a.data, split="val", plots=False, verbose=False)
    rows = []
    for j, c in enumerate(r.ap_class_index):
        rows.append({"class": m.names[int(c)],
                     "box_map50": round(float(r.box.ap50[j]), 4), "mask_map50": round(float(r.seg.ap50[j]), 4),
                     "mask_p": round(float(r.seg.p[j]), 4), "mask_r": round(float(r.seg.r[j]), 4)})
    rows.append({"class": "all", "box_map50": round(float(r.box.map50), 4), "mask_map50": round(float(r.seg.map50), 4),
                 "mask_p": round(float(r.seg.mp), 4), "mask_r": round(float(r.seg.mr), 4)})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
