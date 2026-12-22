"""Step 5: run the trained model on images and save annotated results.

Run:
    python scripts/04_predict_and_check.py --weights runs/bin_picking/bin_parts/weights/best.pt \
        --source data/yolo_tless/images/val

Also try --source with real photos of T-LESS (tless_test_primesense_bop19.zip from BOP)
to measure the sim-to-real gap: that number is a key result for your report.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="image, folder or video")
    ap.add_argument("--conf", type=float, default=0.4)
    args = ap.parse_args()

    model = YOLO(args.weights)
    results = model.predict(args.source, conf=args.conf, save=True,
                            project=str(Path("runs/bin_picking").resolve()), name="predict", exist_ok=True)
    n = sum(len(r.boxes) for r in results)
    print(f"{len(results)} images, {n} parts detected, saved to {results[0].save_dir if results else '-'}")


if __name__ == "__main__":
    main()
