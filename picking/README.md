# Picking: vision-guided bin picking with a Franka Panda (MuJoCo)

The Phase 1 segmentation model now drives a simulated robot. Each episode drops T-LESS
parts into the bin and then loops:

```
top-down camera (640x480, fx=fy=615, same as Phase 1)
  -> YOLO11s-seg masks (your Phase 1 v2 model)
  -> depth: mask pixels to 3D points
  -> grasp 25 mm below the top of the part, centred on its top surface; fingers close
     across the narrow side of the cross-section they will actually hold
  -> 3D collision check: points sampled on the open gripper vs the depth image;
     if every vertical grasp collides, try grasps tilted up to ~30 deg
  -> Panda: approach, descend, close, lift, drop in a tray
```

If nothing can be grasped, the bin is shaken (like a vibrating feeder, nudging parts away
from the walls) and the loop tries again. `--no_tilt` gives the vertical-only baseline.

**Why MuJoCo and not PyBullet:** PyBullet has no Windows wheels for Python 3.11, so it
would need Visual Studio Build Tools. MuJoCo installs with pip, is actively maintained,
and the Panda model comes from MuJoCo Menagerie (Apache-2.0).

## Files

| File | What it does |
|---|---|
| `setup/download_panda.py` | Downloads the Panda arm and gripper model (about 33 MB) |
| `scripts/05_prepare_sim_parts.py` | T-LESS PLY (mm) or your own CAD to STL in metres |
| `scripts/06_pick_bin.py` | The picking experiment: logs, images, summary, optional viewer or video |
| `scripts/07_export_sim_dataset.py` | Optional: MuJoCo images with YOLO labels, for fine-tuning |
| `sim/scene.py` | The cell: bin 400x300x150 mm, camera, tray, parts |
| `sim/robot.py` | IK, smooth joint moves, gravity compensation, gripper |
| `sim/perception.py` | Camera capture, GT and YOLO detectors, grasp planner |

## Run it (Windows, PowerShell)

From the repository root:

```powershell
cd <project folder>
.\.venv\Scripts\Activate.ps1
cd picking
pip install mujoco==3.9.0

python setup/download_panda.py
python scripts/05_prepare_sim_parts.py --tless ..\detection\data\bop\tless

# 1) Baseline with perfect masks from the simulator (tests the robot side alone)
python scripts/06_pick_bin.py --detector gt --episodes 10

# 2) Your Phase 1 model
python scripts/06_pick_bin.py --detector yolo --episodes 10 --weights ..\detection\runs\bin_picking\v2\weights\best.pt

# Watch it live
python scripts/06_pick_bin.py --detector yolo --weights <same best.pt> --episodes 1 --viewer --realtime
```

Results go to `results/<detector>_seed<seed>/`:
- `summary.json`
- `attempts.csv`, with one row per grasp and a failure reason
- `images/`, the camera view with masks and the chosen grasp drawn on it

The script uses the same seed by default, so the gt and yolo runs see the same starting bins.

## Metrics

- **grasp_success_rate**: successful picks divided by attempts.
- **bin_clearance**: parts picked divided by parts that landed in the bin.
- **class_correct_on_success**: the predicted class matches the part that was actually lifted.
- **picks_per_minute_sim**: picks per minute of simulated time.

Failure reasons:
- `empty_gripper`: the fingers closed on nothing.
- `slipped`: the part was held but did not stay up.
- `ik_failed`: the robot could not reach the pose.
- `no_grasp_found:<why>`: every candidate was too wide or would hit a neighbour or the wall.

## Results (6 T-LESS parts per bin, 10 bins, seed 0)

| Version | Masks | Grasp success | Bin clearance |
|---|---|---|---|
| v1 planner (RTX 4050 laptop) | ground truth | 0.87 (26/30) | 0.43 |
| v1 planner (RTX 4050 laptop) | YOLO v2 | 0.81 (17/21) | 0.29 |
| v2 planner, vertical only (`--no_tilt`) | ground truth | 0.91 | 0.53 |
| v2 planner with tilts | ground truth | 0.87 | 0.68 |
| v2 planner with tilts | YOLO v2 | 0.81 | 0.58 |

v2 planner = grasp width measured at the finger height + 3D gripper collision check +
tilted grasps + shake towards the bin centre. (v2 rows from the cloud test; rerun on your laptop.)
The v2 model on 40 MuJoCo images reached mask mAP50 0.95.

## Known limits

These are the next things to work on:
- Tilts are limited to ~30 deg and the approach is a straight line; parts jammed in a corner
  can still be unreachable. A motion planner or a suction tool would help.
- Parts wider than about 70 mm in every direction (for example part 29 lying flat) need a
  suction cup or an angled grasp.
- Collision shapes are convex hulls of the CAD meshes. They are fine for top-down grasps
  but not exact for parts with holes.
- The class label does not change the grasp yet. Phase 3 (6D pose with depth and ICP) will use it.

## Phase 3: 6D pose estimation (`sim/pose.py`, `scripts/08_eval_pose.py`)

Each detected mask is turned into a 3D point cloud from the depth image, and the part's CAD model is registered to it: FPFH features + RANSAC (5 restarts, scored by fitness minus a free-space penalty), then point-to-plane ICP coarse to fine. The result is checked against the simulator's true pose. A pose counts as correct when ADD-S < 10% of the part diameter and the class is right. Depth gets Kinect-style noise (1.2 mm + 1.9 mm·(z-0.4)², 2% dropout).

```powershell
pip install open3d
python scripts/08_eval_pose.py --detector gt --scenes 20
python scripts/08_eval_pose.py --detector yolo --scenes 20 --weights ..\detection\runs\bin_picking\v2\weights\best.pt
```

Output: `results_pose/<detector>_seed0/` with `poses.csv`, `summary.json` and overlay images.

| Masks (20 scenes, noisy depth) | Parts | Pose correct | Median ADD-S | Median t error | Time per part |
|---|---|---|---|---|---|
| Ground truth | 117 | 97.4% | 2.6 mm | 4.1 mm | 0.34 s |
| YOLO v2 | 121 | 93.4% | 1.5 mm | 1.4 mm | 0.35 s |

All 8 YOLO failures were wrong-class masks (the wrong CAD model was fitted).

## Phase 3b: grasps planned on the CAD model (`sim/grasp_pose.py`, `06_pick_bin.py --planner pose`)

Offline, each part's mesh gets a list of grasps: antipodal surface-point pairs (friction cone 15°, width the Panda can open to), 12 approach directions per pair. A grasp is kept only if the open gripper does not cut into the part and at least half of each finger pad touches it. The meshes are replaced by their convex hulls first, because MuJoCo collides with the convex hull of a mesh geom. For a real cell you would use the true mesh.

Online, the 6D pose (Phase 3) moves these grasps into the bin. Approaches within 40° of vertical are checked against the depth image, then ranked: most vertical first, then closest to the centre of mass. If the pose looks unreliable (fitness < 0.6 or free-space violation > 0.15) or no grasp is free, the Phase 2 planner handles that part (`fallback` in the CSV).

```powershell
python scripts/06_pick_bin.py --detector gt --planner pose --episodes 30 --seed 1 --out results_pose_grasp
python scripts/06_pick_bin.py --detector yolo --planner pose --episodes 30 --seed 1 --out results_pose_grasp --weights ..\detection\runs\bin_picking\v2\weights\best.pt
python scripts/06_pick_bin.py --detector gt --planner pose_gt --episodes 30 --seed 1 --out results_pose_grasp   # true pose: upper bound
```

Cloud results, 30 bins (seed 1, 6 parts per bin):

| Masks | Planner | Grasp success | Bin clearance |
|---|---|---|---|
| Ground truth | Phase 2 (mask + depth) | 88.2% (105/119) | 58.7% |
| Ground truth | CAD grasps + estimated pose | 82.7% (110/133) | 61.1% |
| Ground truth | CAD grasps + true pose | 84.7% (127/150) | 71.8% |
| YOLO v2 | Phase 2 (mask + depth) | 90.4% (104/115) | 57.8% |
| YOLO v2 | CAD grasps + estimated pose | 82.4% (117/142) | 65.7% |

The pose planner clears more of the bin, because it finds grasps on parts the Phase 2 planner calls too wide or blocked. It tries more of the hard grasps, so a single attempt succeeds less often. With the true pose, clearance reaches 71.8%. That gap is mostly poses rejected as unreliable (59 rejections), which then go to the fallback planner. Part 01 (the 35 mm cylinder) fails about half the time with every planner. Without it, pose-planned grasps succeed 93–98% of the time.
