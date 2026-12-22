# Detection: synthetic data, YOLO11 segmentation and real-image evaluation

Goal of this phase: render images of industrial parts lying in a bin, with perfect labels,
and train a YOLO model that finds every part. No camera, robot or hand labelling needed.

```
CAD models (T-LESS or your NX parts)
      -> 01 BlenderProc: drop parts in a bin with physics, render RGB + depth + masks + 6D poses (BOP format)
      -> 02 convert BOP -> YOLO labels (boxes or polygons)
      -> 03 train YOLO11 (Ultralytics)
      -> 04 predict + check results
```

The BOP output also stores every part's 6D pose and the depth image. Phase 3 (pose estimation)
and Phase 4 (robot picking) reuse it, so keep the `data/synthetic` folder.

## 0. Set up the environment (once)

Tested layout: Python 3.11, any NVIDIA GPU with 6 GB+ VRAM. Ubuntu or WSL2 is the smoothest path for
BlenderProc. Native Windows also works for most steps; if step 01 fails while writing masks, use WSL2.

```bash
conda create -n binpick python=3.11 -y
conda activate binpick
# 1) PyTorch with CUDA: copy the exact command for your CUDA version from https://pytorch.org/get-started/locally/
# 2) everything else
pip install -r requirements.txt
python setup/check_env.py
```

`check_env.py` prints your GPU and VRAM and tells you whether Isaac Sim is realistic later
(Isaac Sim 6.x lists an RTX 4080 class GPU with 16 GB VRAM as its minimum).

## 1. Get the CAD models

```bash
python setup/download_tless.py --out data/bop
```

This downloads the T-LESS models (30 textureless electrical/industrial parts) from the BOP benchmark.
Optional but recommended for realism: random floor textures (several GB):

```bash
blenderproc download cc_textures data/cc_textures
```

**Your own parts instead (good for the thesis):** export each part from NX as STL in mm into one folder, then

```bash
python scripts/00_prepare_custom_parts.py --stl_dir my_parts --out data/custom_parts
```

## 2. Render synthetic bin scenes

Smoke test first (20 scenes x 5 views = 100 images). The first run downloads Blender automatically.

```bash
blenderproc run scripts/01_generate_bin_scenes.py --bop_parent data/bop --out data/synthetic --num_scenes 20
# with your own parts:
blenderproc run scripts/01_generate_bin_scenes.py --custom_parts data/custom_parts --out data/synthetic_custom --num_scenes 20
# add --cc_textures data/cc_textures if you downloaded them
```

Open `data/synthetic/bop_data/tless/train_pbr/000000/rgb/` and look at the images. When they look right,
render the real dataset (500 to 1000 scenes, an overnight run on a laptop). Use a NEW `--out` folder
for each full run, or delete the old one first.

Useful knobs: `--obj_ids 1 5 11 19 25 29` (which T-LESS parts), `--min_parts / --max_parts`,
`--views`, `--samples` (render quality), `--seed`.

Shortcut: BOP also publishes 50,000 ready-made synthetic T-LESS images (`tless_train_pbr.zip`, very large).
Step 02 converts those too, which is a good baseline to compare your own generator against.

## 3. Convert to YOLO format

```bash
python scripts/02_bop_to_yolo.py --bop_split data/synthetic/bop_data/tless/train_pbr --out data/yolo_tless
# masks instead of boxes (recommended for Phase 3):
python scripts/02_bop_to_yolo.py --bop_split data/synthetic/bop_data/tless/train_pbr --out data/yolo_tless_seg --task segment
```

All views of one scene go to the same split, so validation images are never near-copies of training images.
Parts less than 15% visible are skipped (`--min_visib`).

## 4. Train

```bash
python scripts/03_train_yolo.py --data data/yolo_tless/data.yaml                       # boxes
python scripts/03_train_yolo.py --data data/yolo_tless_seg/data.yaml --model yolo11s-seg.pt --name bin_parts_seg
```

Weights land in `runs/bin_picking/<name>/weights/best.pt`. Lesson from the car damage project:
do not freeze layers when fine-tuning on a new domain like this.

## 5. Check results

```bash
python scripts/04_predict_and_check.py --weights runs/bin_picking/bin_parts/weights/best.pt --source data/yolo_tless/images/val
```

Phase 1 is done when:
- val mAP50-95 on synthetic images is above 0.7 (synthetic val is easy, so this should be reachable), and
- you have measured mAP on **real** T-LESS test images. Download `tless_test_primesense_bop19.zip` from BOP,
  convert it with the same part ids and everything in val:
  `python scripts/02_bop_to_yolo.py --bop_split data/bop/tless/test_primesense --out data/yolo_tless_real --obj_ids 1 5 11 19 25 29 --val_frac 1.0`
  then `yolo val model=runs/bin_picking/bin_parts/weights/best.pt data=data/yolo_tless_real/data.yaml`.
  The gap between synthetic and real mAP is your first real result.

## Files

| File | What it does |
|---|---|
| `setup/check_env.py` | Checks Python, CUDA GPU, VRAM and packages |
| `setup/download_tless.py` | Downloads T-LESS CAD models from BOP |
| `scripts/00_prepare_custom_parts.py` | Turns NX STL exports into meshes the generator can use |
| `scripts/01_generate_bin_scenes.py` | BlenderProc bin-scene renderer (BOP output) |
| `scripts/02_bop_to_yolo.py` | BOP -> YOLO boxes or polygons, scene-wise train/val split |
| `scripts/03_train_yolo.py` | YOLO11 training with augmentations tuned for top-down bin images |
| `scripts/04_predict_and_check.py` | Runs the model on images and saves annotated output |

What was tested before delivery: steps 00, 02, 03 and 04 ran end to end on a small fake BOP dataset
(CPU, 1 epoch). Step 01 was checked against the BlenderProc 2.8.0 API but not rendered, because
rendering needs Blender and a GPU. If it errors, paste the message into the project chat.
