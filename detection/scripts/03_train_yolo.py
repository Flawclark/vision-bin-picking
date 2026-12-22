"""Step 4: train YOLO on the synthetic bin images (same Ultralytics API you already know).

Run:
    python scripts/03_train_yolo.py --data data/yolo_tless/data.yaml
    python scripts/03_train_yolo.py --data data/yolo_tless_seg/data.yaml --model yolo11s-seg.pt

Tips for a laptop GPU:
  * batch=-1 lets Ultralytics pick the largest batch that fits your VRAM.
  * Out of memory? use --model yolo11n.pt or --imgsz 512.
  * yolo26s.pt (newer family) is a drop-in swap once yolo11s works.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s.pt", help="yolo11s.pt (boxes) or yolo11s-seg.pt (masks)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1)
    ap.add_argument("--name", default="bin_parts")
    ap.add_argument("--workers", type=int, default=4, help="use 0 on Windows if dataloader errors appear")
    args = ap.parse_args()

    model = YOLO(args.model)  # COCO-pretrained weights: fine-tune, do not freeze layers
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=str(Path("runs/bin_picking").resolve()),  # absolute: weights land in ./runs/bin_picking/<name>
        name=args.name,
        patience=25,          # stop early when val mAP stops improving
        cos_lr=True,
        close_mosaic=10,
        # Synthetic -> real gap: extra colour/brightness jitter helps the model ignore render artefacts.
        hsv_h=0.02, hsv_s=0.6, hsv_v=0.5,
        degrees=180.0,        # top-down camera: parts can appear at any in-plane rotation
        flipud=0.5, fliplr=0.5,
        plots=True,
    )
    print(f"\nBest weights: {Path(model.trainer.best)}")
    metrics = model.val(project=str(Path("runs/bin_picking").resolve()), name=f"{args.name}_val")
    print(f"\nval mAP50-95: {metrics.box.map:.3f}   mAP50: {metrics.box.map50:.3f}")
    print("Per-class AP50-95:")
    for i, ap_ in enumerate(metrics.box.maps):
        print(f"  {model.names[i]}: {ap_:.3f}")


if __name__ == "__main__":
    main()
