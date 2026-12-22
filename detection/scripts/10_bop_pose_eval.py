"""Phase 5 step 3: 6D pose on REAL T-LESS test images, scored with the BOP metrics (bop_toolkit).

Same pose method as Phase 3 (mask -> depth points -> FPFH + RANSAC + ICP on the CAD model, scored by
fitness minus a free-space penalty), but on the real Primesense test images instead of MuJoCo renders.

Masks come from either
  --masks yolo  : your YOLO segmentation model (e.g. runs/bin_picking/pbr30_5k/weights/best.pt)
  --masks gt    : the ground-truth visible masks (upper bound: shows the pose step alone)

Scoring follows the BOP 6D localization protocol (BOP'19):
  - targets = GT instances of the chosen objects with visible fraction >= 10 %
  - per image and object, the top-n estimates by score are kept (n = number of targets)
  - estimates are greedily matched to GT poses, per threshold
  - AR_MSSD: MSSD / diameter, thresholds 0.05 ... 0.50
  - AR_MSPD: MSPD * 640 / image width, thresholds 5 ... 50 px
  - errors are symmetry-aware (models_info.json symmetries), from bop_toolkit_lib.pose_error
  - VSD is skipped (needs an OpenGL renderer), so the reported AR is the mean of MSSD and MSPD only.
Also reported: ADD-S < 10 % of the diameter (the Phase 3 criterion).

A BOP-format results CSV (scene_id,im_id,obj_id,score,R,t,time) is written too, so the official
bop_toolkit scripts can be run on it later.

    pip install --no-deps git+https://github.com/thodan/bop_toolkit
    python scripts/10_bop_pose_eval.py --masks gt --name gt
    python scripts/10_bop_pose_eval.py --masks yolo --weights runs/bin_picking/pbr30_5k/weights/best.pt --name pbr30_5k
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

try:
    from bop_toolkit_lib import misc, pose_error, pose_matching
except ImportError as e:
    raise SystemExit(f"could not import bop_toolkit ({e}). Install it and its small dependencies with:\n"
                     "  pip install scipy pypng\n"
                     "  pip install --no-deps git+https://github.com/thodan/bop_toolkit")

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

VOXEL = 0.003  # 3 mm (global registration)
FINE = 0.001   # 1 mm (flip check)
MSSD_TH = np.arange(0.05, 0.51, 0.05)
MSPD_TH = np.arange(5, 51, 5)
VISIB_MIN = 0.1


# ------------------------------------------------------------------ models
def _o3d(points):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(points, float))
    return pc


def _features(pc):
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 3, max_nn=30))
    return o3d.pipelines.registration.compute_fpfh_feature(
        pc, o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 6, max_nn=100))


def load_ply_vertices(path):
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, float)


class Models:
    def __init__(self, bop_dir, obj_ids, model_dir="models_cad"):
        info = json.load(open(Path(bop_dir) / "models_eval" / "models_info.json"))
        self.m = {}
        for oid in obj_ids:
            mesh = trimesh.load(Path(bop_dir) / model_dir / f"obj_{oid:06d}.ply", force="mesh")
            pts, _ = trimesh.sample.sample_surface(mesh, 20000, seed=0)
            pc = _o3d(pts / 1000.0).voxel_down_sample(VOXEL)  # BOP models are in mm
            mi = info[str(oid)]
            fine = _o3d(pts / 1000.0).voxel_down_sample(FINE)
            fine.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=FINE * 4, max_nn=30))
            self.m[oid] = {
                "fine": fine,
                "pc": pc, "feat": _features(pc), "pts": np.asarray(pc.points),
                "eval_pts": load_ply_vertices(Path(bop_dir) / "models_eval" / f"obj_{oid:06d}.ply"),  # mm
                "diameter": float(mi["diameter"]),  # mm
                "syms": misc.get_symmetry_transformations(mi, 0.01),
            }


# ------------------------------------------------------------------ pose
def backproject(us, vs, z, K):
    x = (us - K[0, 2]) * z / K[0, 0]
    y = (vs - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], 1)


def observed_cloud(mask, depth_m, K):
    m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    vs, us = np.nonzero(m)
    if len(us) < 80:
        return None
    z = depth_m[vs, us]
    keep = z > 0.05
    if keep.sum() < 80:
        return None
    raw = _o3d(backproject(us[keep], vs[keep], z[keep], K))
    raw, _ = raw.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    pc = raw.voxel_down_sample(VOXEL)
    if len(pc.points) < 40:
        return None
    return pc, raw.voxel_down_sample(FINE * 1.5)


def free_space_violation(pts_cam, depth_m, K, margin=0.008):
    """Fraction of posed model points that would sit > 8 mm in front of the measured surface."""
    z = pts_cam[:, 2]
    ok = z > 0.05
    u = np.round(K[0, 0] * pts_cam[:, 0] / np.where(ok, z, 1) + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pts_cam[:, 1] / np.where(ok, z, 1) + K[1, 2]).astype(int)
    h, w = depth_m.shape
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ok[ok] &= depth_m[v[ok], u[ok]] > 0.05
    if not ok.any():
        return 1.0
    return float(np.mean(z[ok] < depth_m[v[ok], u[ok]] - margin))


def estimate_pose(M, mask, depth_m, K, restarts, flip_check=True):
    """4x4 model -> camera pose (metres) and a quality score, or None."""
    clouds = observed_cloud(mask, depth_m, K)
    if clouds is None:
        return None
    obs, obs_fine = clouds
    obs_feat = _features(obs)
    reg = o3d.pipelines.registration
    best = None
    for _ in range(restarts):
        ransac = reg.registration_ransac_based_on_feature_matching(
            M["pc"], obs, M["feat"], obs_feat, True, VOXEL * 2.0,
            reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(VOXEL * 2.0)],
            reg.RANSACConvergenceCriteria(40000, 0.999))
        T = ransac.transformation
        for thr in (VOXEL * 3, VOXEL * 1.2):
            icp = reg.registration_icp(obs, M["pc"], thr, np.linalg.inv(T), reg.TransformationEstimationPointToPlane())
            T = np.linalg.inv(icp.transformation)
        fit = reg.evaluate_registration(obs, M["pc"], VOXEL * 1.5, np.linalg.inv(T))
        viol = free_space_violation(M["pts"] @ T[:3, :3].T + T[:3, 3], depth_m, K)
        score = fit.fitness - 2.0 * viol
        if best is None or score > best["score"]:
            best = {"T": T, "fitness": fit.fitness, "violation": viol, "score": score}
    if flip_check:
        best["T"], best["flipped"] = check_flips(M, obs_fine, best["T"], depth_m, K)
    return best


FLIPS = [np.diag([1, 1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1]), np.diag([-1, -1, 1])]  # 180 deg about x, y, z


def check_flips(M, obs_f, T, depth_m, K):
    """Near-symmetric parts: a pose flipped 180 deg fits the coarse 3 mm cloud almost as well.
    Try the pose and its three 180-degree flips about the model axes, refine each with fine ICP
    on 1 mm clouds and keep the one whose surface matches the measured points most closely."""
    reg = o3d.pipelines.registration
    best = None
    for k, F in enumerate(FLIPS):
        Tk = T.copy()
        Tk[:3, :3] = T[:3, :3] @ F
        for thr in (0.004, 0.002):
            icp = reg.registration_icp(obs_f, M["fine"], thr, np.linalg.inv(Tk), reg.TransformationEstimationPointToPlane())
            Tk = np.linalg.inv(icp.transformation)
        ev = reg.evaluate_registration(obs_f, M["fine"], 0.0015, np.linalg.inv(Tk))
        viol = free_space_violation(np.asarray(M["fine"].points) @ Tk[:3, :3].T + Tk[:3, 3], depth_m, K, 0.005)
        score = ev.fitness - 2.0 * viol - 50.0 * ev.inlier_rmse
        if best is None or score > best[0]:
            best = (score, Tk, k)
    return best[1], best[2] > 0


# ------------------------------------------------------------------ masks
def gt_masks(split_dir, scene_id, im_id, targets):
    out = []
    for gi, oid in targets:
        p = split_dir / f"{scene_id:06d}" / "mask_visib" / f"{im_id:06d}_{gi:06d}.png"
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            out.append({"obj_id": oid, "mask": m > 127, "conf": 1.0})
    return out


def yolo_masks(model, rgb_path, conf, wanted):
    r = model(str(rgb_path), conf=conf, retina_masks=True, verbose=False)[0]
    if r.masks is None:
        return []
    masks = r.masks.data.cpu().numpy() > 0.5
    out = []
    for m, c, s in zip(masks, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        name = r.names[int(c)]
        oid = int(name.split("_")[-1]) if "_" in name else int(c) + 1
        if oid in wanted:
            out.append({"obj_id": oid, "mask": m, "conf": float(s)})
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bop_dir", default="data/bop/tless")
    ap.add_argument("--split", default="test_primesense")
    ap.add_argument("--masks", choices=["gt", "yolo"], required=True)
    ap.add_argument("--weights", default="runs/bin_picking/pbr30_5k/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--obj_ids", type=int, nargs="+", default=[1, 5, 11, 19, 25, 29],
                    help="objects to evaluate (default: our 6 parts; use 0 for all 30)")
    ap.add_argument("--scenes", type=int, nargs="*", default=None, help="default: all scenes in the split")
    ap.add_argument("--max_ims", type=int, default=0, help="images per scene (0 = all); small for a quick test")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--no_flip_check", action="store_true", help="skip the fine 180-degree flip check (ablation)")
    ap.add_argument("--vis", type=int, default=20, help="save this many overlay images")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="results_bop")
    a = ap.parse_args()

    o3d.utility.random.seed(0)  # repeatable RANSAC
    obj_ids = list(range(1, 31)) if a.obj_ids == [0] else a.obj_ids
    split_dir = Path(a.bop_dir) / a.split
    out_dir = Path(a.out) / (a.name or a.masks)
    (out_dir / "vis").mkdir(parents=True, exist_ok=True)
    print(f"loading {len(obj_ids)} models ...", flush=True)
    models = Models(a.bop_dir, obj_ids)
    yolo = None
    if a.masks == "yolo":
        from ultralytics import YOLO
        yolo = YOLO(a.weights)

    scenes = a.scenes or sorted(int(p.name) for p in split_dir.iterdir() if p.is_dir() and p.name.isdigit())
    n_targets = defaultdict(int)                      # obj -> number of targets
    hits = {k: defaultdict(lambda: np.zeros(10)) for k in ("mssd", "mspd")}  # obj -> matched per threshold
    hits_adds = defaultdict(int)
    n_est, n_none, n_vis, t_total, n_ims = 0, 0, 0, 0.0, 0
    bop_rows = []

    for sid in scenes:
        sd = split_dir / f"{sid:06d}"
        cams = json.load(open(sd / "scene_camera.json"))
        gts = json.load(open(sd / "scene_gt.json"))
        infos = json.load(open(sd / "scene_gt_info.json"))
        im_ids = sorted(int(k) for k in gts)
        if a.max_ims:
            im_ids = im_ids[:a.max_ims]
        t_scene = time.time()
        for im in im_ids:
            gt, info = gts[str(im)], infos[str(im)]
            targets = [(i, g["obj_id"]) for i, g in enumerate(gt)
                       if g["obj_id"] in obj_ids and info[i]["visib_fract"] >= VISIB_MIN]
            if not targets:
                continue
            n_ims += 1
            cam = cams[str(im)]
            K = np.array(cam["cam_K"], float).reshape(3, 3)
            rgb_path = next((sd / "rgb").glob(f"{im:06d}.*"))
            depth = cv2.imread(str(sd / "depth" / f"{im:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
            depth_m = depth * float(cam.get("depth_scale", 1.0)) / 1000.0
            width = depth.shape[1]
            inst = defaultdict(int)
            for _, oid in targets:
                inst[oid] += 1
                n_targets[oid] += 1

            t0 = time.time()
            dets = gt_masks(split_dir, sid, im, targets) if yolo is None else yolo_masks(yolo, rgb_path, a.conf, set(inst))
            # BOP localization: keep the top-n detections per object (n = number of targets)
            dets.sort(key=lambda d: -d["conf"])
            kept, cnt = [], defaultdict(int)
            for d in dets:
                if cnt[d["obj_id"]] < inst[d["obj_id"]]:
                    kept.append(d)
                    cnt[d["obj_id"]] += 1
            ests = []
            for d in kept:
                M = models.m[d["obj_id"]]
                p = estimate_pose(M, d["mask"], depth_m, K, a.restarts, not a.no_flip_check)
                if p is None:
                    n_none += 1
                    continue
                p["obj_id"], p["score_bop"] = d["obj_id"], d["conf"] * max(p["score"], 0.01)
                ests.append(p)
            dt = time.time() - t0
            t_total += dt
            n_est += len(ests)

            # ---- errors against every GT instance of the same object
            for oid in inst:
                o_ests = [e for e in ests if e["obj_id"] == oid]
                gt_ids = [i for i, g in enumerate(gt) if g["obj_id"] == oid]
                valid = {i: (info[i]["visib_fract"] >= VISIB_MIN) for i in gt_ids}
                M = models.m[oid]
                errs = {"mssd": [], "mspd": [], "adds": []}
                for k, e in enumerate(o_ests):
                    R_e, t_e = e["T"][:3, :3], e["T"][:3, 3:4] * 1000.0  # mm
                    em, ep, ea = {}, {}, {}
                    for i in gt_ids:
                        R_g = np.array(gt[i]["cam_R_m2c"], float).reshape(3, 3)
                        t_g = np.array(gt[i]["cam_t_m2c"], float).reshape(3, 1)
                        em[i] = [pose_error.mssd(R_e, t_e, R_g, t_g, M["eval_pts"], M["syms"]) / M["diameter"]]
                        ep[i] = [pose_error.mspd(R_e, t_e, R_g, t_g, K, M["eval_pts"], M["syms"]) * 640.0 / width]
                        ea[i] = [pose_error.adi(R_e, t_e, R_g, t_g, M["eval_pts"]) / M["diameter"]]
                    vf = {i: info[i]["visib_fract"] for i in gt_ids}
                    for key, ed in (("mssd", em), ("mspd", ep), ("adds", ea)):
                        errs[key].append({"est_id": k, "score": e["score_bop"], "errors": ed, "gt_visib_fracts": vf})
                for key, ths in (("mssd", MSSD_TH), ("mspd", MSPD_TH)):
                    for j, th in enumerate(ths):
                        m = pose_matching.match_poses(errs[key], [th], inst[oid], valid)
                        hits[key][oid][j] += sum(valid[x["gt_id"]] for x in m)
                m = pose_matching.match_poses(errs["adds"], [0.1], inst[oid], valid)
                hits_adds[oid] += sum(valid[x["gt_id"]] for x in m)

            for e in ests:
                R, t = e["T"][:3, :3], e["T"][:3, 3] * 1000.0
                bop_rows.append([sid, im, e["obj_id"], f"{e['score_bop']:.4f}",
                                 " ".join(f"{x:.6f}" for x in R.ravel()), " ".join(f"{x:.3f}" for x in t), f"{dt:.3f}"])

            if n_vis < a.vis and ests:
                img = cv2.imread(str(rgb_path))
                for e in ests:
                    pts = models.m[e["obj_id"]]["pts"] @ e["T"][:3, :3].T + e["T"][:3, 3]
                    uv = (pts @ K.T)
                    uv = (uv[:, :2] / uv[:, 2:]).round().astype(int)
                    ok = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
                    img[uv[ok, 1], uv[ok, 0]] = (0, 255, 0)
                    cv2.putText(img, f"{e['obj_id']:02d}", tuple(int(x) for x in uv[ok].mean(0)) if ok.any() else (5, 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imwrite(str(out_dir / "vis" / f"{sid:06d}_{im:06d}.jpg"), img)
                n_vis += 1
        print(f"scene {sid:2d}: {len(im_ids)} images, {time.time() - t_scene:.0f} s, "
              f"targets so far {sum(n_targets.values())}", flush=True)

    # ---- summary
    rows = []
    tot_t = sum(n_targets.values())
    for oid in obj_ids + ["all"]:
        if oid == "all":
            nt = tot_t
            ms = sum(hits["mssd"].values()) if hits["mssd"] else np.zeros(10)
            mp = sum(hits["mspd"].values()) if hits["mspd"] else np.zeros(10)
            ad = sum(hits_adds.values())
        else:
            nt = n_targets[oid]
            ms, mp, ad = hits["mssd"][oid], hits["mspd"][oid], hits_adds[oid]
        if nt == 0:
            continue
        ar_ms, ar_mp = float(np.mean(ms / nt)), float(np.mean(mp / nt))
        rows.append({"obj": oid if oid == "all" else f"{oid:02d}", "targets": nt,
                     "AR_MSSD": round(ar_ms, 3), "AR_MSPD": round(ar_mp, 3), "AR_no_VSD": round((ar_ms + ar_mp) / 2, 3),
                     "ADD-S<0.1d": round(ad / nt, 3)})

    with open(out_dir / "bop_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / f"{a.name or a.masks}_tless-test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        w.writerows(bop_rows)
    print(f"\n{n_ims} images, {tot_t} targets, {n_est} poses ({n_none} masks too small for a pose), "
          f"{t_total / max(n_ims, 1):.2f} s per image")
    print(f"{'obj':>4} {'targets':>8} {'AR_MSSD':>8} {'AR_MSPD':>8} {'AR(noVSD)':>9} {'ADD-S':>6}")
    for r in rows:
        print(f"{r['obj']:>4} {r['targets']:>8} {r['AR_MSSD']:>8.3f} {r['AR_MSPD']:>8.3f} {r['AR_no_VSD']:>9.3f} {r['ADD-S<0.1d']:>6.3f}")
    print(f"saved {out_dir / 'bop_summary.csv'}")


if __name__ == "__main__":
    main()
