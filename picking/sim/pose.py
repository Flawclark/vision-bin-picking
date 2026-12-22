"""6D pose of each detected part: register the part's CAD model to its masked depth points.

Pipeline per detection (all in world coordinates, metres):
  1. mask pixels + depth -> observed points (only the visible, mostly top, surface)
  2. global registration: FPFH features + RANSAC, several restarts
  3. refinement: point-to-plane ICP, coarse then fine
  4. scoring: fitness (observed points explained by the model) minus a free-space penalty
     (model points that would sit in FRONT of the observed surface, which the camera would
     have seen). The penalty removes the many flipped poses that fit a partial view.

The CAD frame of each part is its MuJoCo body frame, so the ground-truth pose for evaluation
is simply the body pose (data.xpos, data.xmat).
"""
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

# RANSAC prints "too few correspondences" for small, occluded masks; those poses are scored low
# and rejected anyway, so keep the console readable
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

from .scene import IMG_W, IMG_H, FX, load_parts
from .perception import CX, CY

VOXEL = 0.003  # 3 mm


def _o3d(points):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(points, float))
    return pc


def _features(pc, voxel):
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
    f = o3d.pipelines.registration.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 6, max_nn=100))
    return f


class PartModels:
    """Point clouds (with normals and FPFH features) sampled from each part's mesh."""

    def __init__(self, parts_dir, n_points=4000, seed=0):
        self.models = {}
        for p in load_parts(parts_dir):
            mesh = trimesh.load(Path(parts_dir) / p["file"], force="mesh")
            pts, _ = trimesh.sample.sample_surface(mesh, n_points * 5, seed=seed)
            pc = _o3d(pts).voxel_down_sample(VOXEL)
            feat = _features(pc, VOXEL)
            diam = float(np.linalg.norm(mesh.bounding_box.extents))
            self.models[p["id"]] = {"pc": pc, "feat": feat, "pts": np.asarray(pc.points), "diameter": diam}


class PoseEstimator:
    def __init__(self, models, restarts=5, seed=0):
        self.models = models
        self.restarts = restarts
        self.rng = np.random.default_rng(seed)

    def observed_cloud(self, mask, depth, cam, d):
        m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # drop edge pixels
        vs, us = np.nonzero(m)
        if len(us) < 80:
            return None
        keep = depth[vs, us] > 0.05  # missing depth pixels are 0
        us, vs = us[keep], vs[keep]
        if len(us) < 80:
            return None
        pc = _o3d(cam.pixels_to_world(d, us, vs, depth)).voxel_down_sample(VOXEL)
        pc, _ = pc.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        return pc if len(pc.points) >= 40 else None

    def free_space_violation(self, pts_world, depth, cam, d):
        """Fraction of model points that would be in front of the observed surface by > 6 mm."""
        R = d.cam_xmat[cam.cam].reshape(3, 3)
        pc = (pts_world - d.cam_xpos[cam.cam]) @ R
        z = -pc[:, 2]
        u = np.round(CX + FX * pc[:, 0] / z).astype(int)
        v = np.round(CY - FX * pc[:, 1] / z).astype(int)
        ok = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H) & (z > 0)
        ok[ok] &= depth[v[ok], u[ok]] > 0.05  # ignore missing depth
        if not ok.any():
            return 1.0
        return float(np.mean(z[ok] < depth[v[ok], u[ok]] - 0.008))

    def estimate(self, part_id, mask, depth, cam, d):
        """Returns dict(T=4x4 world pose of the CAD frame, fitness, rmse, violation, score) or None."""
        M = self.models.get(part_id)
        obs = self.observed_cloud(mask, depth, cam, d)
        if M is None or obs is None:
            return None
        obs_feat = _features(obs, VOXEL)
        reg = o3d.pipelines.registration
        best = None
        for k in range(self.restarts):
            # register model -> observed (so the result is the model pose in the world)
            ransac = reg.registration_ransac_based_on_feature_matching(
                M["pc"], obs, M["feat"], obs_feat, True, VOXEL * 2.0,
                reg.TransformationEstimationPointToPoint(False), 3,
                [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(VOXEL * 2.0)],
                reg.RANSACConvergenceCriteria(40000, 0.999))
            T = ransac.transformation
            for thr in (VOXEL * 3, VOXEL * 1.2):  # coarse then fine ICP (observed -> posed model)
                icp = reg.registration_icp(obs, M["pc"], thr, np.linalg.inv(T), reg.TransformationEstimationPointToPlane())
                T = np.linalg.inv(icp.transformation)
            fit = reg.evaluate_registration(obs, M["pc"], VOXEL * 1.5, np.linalg.inv(T))
            pts_w = M["pts"] @ T[:3, :3].T + T[:3, 3]
            viol = self.free_space_violation(pts_w, depth, cam, d)
            score = fit.fitness - 2.0 * viol
            if best is None or score > best["score"]:
                best = {"T": T, "fitness": fit.fitness, "rmse": fit.inlier_rmse, "violation": viol, "score": score}
        return best


# ---------------------------------------------------------------- evaluation
def pose_errors(T_est, T_gt, model_pts):
    """Translation error (mm), rotation error (deg), ADD and ADD-S (mm)."""
    te = np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * 1000
    Rd = T_est[:3, :3] @ T_gt[:3, :3].T
    re = np.degrees(np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1)))
    pe = model_pts @ T_est[:3, :3].T + T_est[:3, 3]
    pg = model_pts @ T_gt[:3, :3].T + T_gt[:3, 3]
    add = np.mean(np.linalg.norm(pe - pg, axis=1)) * 1000
    tree = o3d.geometry.KDTreeFlann(_o3d(pg))
    nn = [tree.search_knn_vector_3d(p, 1)[2][0] for p in pe]
    adds = np.mean(np.sqrt(nn)) * 1000
    return te, re, add, adds


def draw_pose(img_bgr, T, model_pts, cam, d, color):
    """Project the posed model points onto the image."""
    pw = model_pts @ T[:3, :3].T + T[:3, 3]
    R = d.cam_xmat[cam.cam].reshape(3, 3)
    pc = (pw - d.cam_xpos[cam.cam]) @ R
    z = -pc[:, 2]
    u = np.round(CX + FX * pc[:, 0] / z).astype(int)
    v = np.round(CY - FX * pc[:, 1] / z).astype(int)
    ok = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    img_bgr[v[ok], u[ok]] = color
    # draw the CAD frame axes (x red, y green, z blue), 30 mm long
    o = T[:3, 3]
    for ax, col in zip(T[:3, :3].T, [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        a = np.stack([o, o + 0.03 * ax])
        pa = (a - d.cam_xpos[cam.cam]) @ R
        ua = (CX + FX * pa[:, 0] / -pa[:, 2]).astype(int)
        va = (CY - FX * pa[:, 1] / -pa[:, 2]).astype(int)
        cv2.line(img_bgr, (ua[0], va[0]), (ua[1], va[1]), col, 2)
    return img_bgr
