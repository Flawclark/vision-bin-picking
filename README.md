# Vision-guided robotic bin picking, trained only on synthetic data

A Franka Panda in MuJoCo empties a bin of industrial parts using a camera, YOLO11 instance segmentation, 6D pose estimation on the CAD model and pre-planned grasps. No real robot, camera or hand-labelled image was used. The perception models are also tested on **real** RGB-D images from the public [T-LESS](http://cmp.felk.cvut.cz/t-less/) benchmark, scored with the official BOP metrics.

![Robot view and overview while picking](docs/img/demo.gif)

| Result | Value |
|---|---|
| Grasp success in simulation (YOLO masks + pose planner, 50 bins) | **96.3%** |
| Share of each bin emptied (same) | **78.7%**, +11.7 points vs a mask-only planner (95% CI +7.3 to +16.7) |
| Real-image mask mAP50, trained on synthetic renders only (6 parts) | **0.534** (own BlenderProc data: 0.103) |
| 6D pose on real T-LESS depth, BOP AR (MSSD + MSPD) | **0.450** with true masks, **0.215** end to end |

## How it works

```
CAD models (T-LESS) ──► synthetic RGB images ──► YOLO11s-seg (instance masks + part class)
                                                     │
 MuJoCo cell: bin, top RGB-D camera, Panda ──► mask + depth ──► 6D pose: FPFH + RANSAC + ICP on the CAD model
                                                                     │
                     grasps pre-planned on each CAD model (antipodal, pad support, convex hull)
                                                                     │
                     placed with the pose ─► collision check vs depth ─► pick, lift, drop in tray
                     (no valid pose → mask + depth fallback planner; stuck → shake the bin)
```

| Stage | Method |
|---|---|
| Synthetic data | BlenderProc 2.8 renders with domain randomization (lights, textures, distractors, tilted cameras); BOP `train_pbr` renders for the transfer study |
| Detection | Ultralytics YOLO11s-seg, 30 T-LESS classes |
| Robot cell | MuJoCo 3.9, Franka Panda from MuJoCo Menagerie, bin 400 x 300 x 150 mm, 640 x 480 RGB-D camera |
| Pose | Open3D 0.20: FPFH features + RANSAC (5 restarts) + point-to-plane ICP, scored by fitness minus a free-space penalty |
| Grasping | Antipodal grasps on the convex hull (MuJoCo collides hulls), at least 50% finger-pad contact, up to 30 deg tilt, collision check against the depth image |
| Evaluation | 50 paired bins per setup, Wilson and bootstrap CIs; real-image mAP50; BOP AR_MSSD / AR_MSPD via `bop_toolkit` |

## Results

### Picking in simulation

![Picking results](docs/img/chart_picking.png)

Planning on the estimated 6D pose clears 7.7 (true masks) to 11.7 (YOLO masks) more points of each bin than the mask-and-depth heuristic. The true pose adds only 3.7 points more. Parts left behind are seen but unreachable. Full table: [results/picking_phase5_summary.md](results/picking_phase5_summary.md).

Two simulation bugs mattered and are worth knowing:
- Round parts kept rolling between photo and grasp: MuJoCo `condim=4` ignores rolling friction. `condim=6` plus waiting for parts to settle took part 01 from 40-55% to 100% grasp success.
- Grasps planned on the true mesh failed because MuJoCo collides each mesh as its convex hull. Planning on the hull fixed it.

### Synthetic-to-real detection

![Detection on real images](docs/img/chart_detection.png)

All models were trained on synthetic images only and scored on 1,000 real T-LESS Primesense images. Lessons: our own randomized data overfit (0.99 synthetic, 0.10 real); training only our 6 classes on BOP renders failed (0.045) because look-alike T-LESS objects were learned as background; labelling all 30 objects and using 5k instead of 2k renders reached 0.534.

### 6D pose on real images (BOP protocol)

![Pose on real images](docs/img/chart_pose.png)

BOP 6D localization on our 6 parts (1,592 targets, at least 10% visible), errors from the official `bop_toolkit_lib`. VSD is not computed (it needs an OpenGL renderer), so AR is the mean of AR_MSSD and AR_MSPD and is not a leaderboard number. ADD-S is 0.89 but AR is 0.45: positions are right, while near-symmetric parts often come out flipped by 180 deg. A finer 1 mm refit of the four flips changed only 14 of 1,477 poses, because sensor noise hides the small features that tell them apart. With YOLO masks, missed detections (parts 05 and 19) dominate.

| Simulation: CAD models at estimated poses | Real T-LESS image: estimated poses |
|---|---|
| ![](docs/img/pose_sim.jpg) | ![](docs/img/pose_real.jpg) |

## Repository

```
detection/   synthetic data, YOLO training, real-image evaluation, BOP pose evaluation on real T-LESS
  setup/       download_tless.py, download_pbr_chunks.py (BOP train_pbr chunks via HTTP range requests), check_env.py
  scripts/     01_generate_bin_scenes.py (BlenderProc), 02_bop_to_yolo.py, 03_train_yolo.py,
               val_per_class.py, 10_bop_pose_eval.py
picking/     MuJoCo robot cell, perception, pose, grasping, experiments
  sim/         scene.py, robot.py, perception.py, pose.py, grasp_pose.py
  scripts/     05_prepare_sim_parts.py, 06_pick_bin.py, 08_eval_pose.py, 09_eval_summary.py, run_phase5.ps1
results/     summary tables and CSVs behind the charts
docs/img/    figures
```

## Run it

Tested on Windows 11, Python 3.11, RTX 4050 laptop (6 GB). Install PyTorch with CUDA first, then:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r detection/requirements.txt -r picking/requirements.txt

# data: T-LESS models + test images, a few BOP train_pbr chunks
cd detection
python setup/download_tless.py
python setup/download_pbr_chunks.py --chunks 0 1 2 3 4 --out data/bop/tless

# train the detector on synthetic renders, score it on real images
python scripts/02_bop_to_yolo.py --bop_split data/bop/tless/train_pbr --out data/yolo_pbr30 --task segment --views_per_scene 25
python scripts/03_train_yolo.py --data data/yolo_pbr30/data.yaml --model yolo11s-seg.pt --epochs 60 --name pbr30
python scripts/val_per_class.py --weights runs/bin_picking/pbr30/weights/best.pt --data <real T-LESS data.yaml> --out real.csv

# robot cell
cd ../picking
python setup/download_panda.py
python scripts/05_prepare_sim_parts.py --tless ../detection/data/bop/tless
python scripts/06_pick_bin.py --detector yolo --weights <best.pt> --planner pose --episodes 10
python scripts/06_pick_bin.py --detector yolo --weights <best.pt> --planner pose --episodes 1 --video demo.mp4 --demo
```

See [detection/README.md](detection/README.md) and [picking/README.md](picking/README.md) for every option.

## Limitations and next steps

- Picking is simulated; real images test detection and pose, not grasping.
- Detection recall on real images is the main gap. More BOP renders (10-20 of the 50 chunks) and occlusion-heavy training are the next step.
- Depth-only registration cannot resolve near-symmetric flips; an RGB-aware method (edges, FoundationPose) would.
- Most leftover parts are unreachable for a top-down parallel gripper; side grasps or suction would help.

## Credits and licences

- T-LESS dataset (Hodan et al., WACV 2017) and BOP toolkit, [bop.felk.cvut.cz](https://bop.felk.cvut.cz/). Data and models are downloaded by the setup scripts, not stored here.
- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0), downloaded by `picking/setup/download_panda.py`.
- MuJoCo, Open3D, BlenderProc, and Ultralytics YOLO11 (AGPL-3.0, installed as a dependency).
- Code in this repository: MIT licence (see LICENSE).
