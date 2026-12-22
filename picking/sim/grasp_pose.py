"""Phase 3b: grasps planned on the CAD model and placed with the estimated 6D pose.

Offline, per part (GraspDB): sample the mesh surface, find antipodal point pairs (outward normals
facing each other within a 15 deg friction cone, width the Panda can open to), and for each pair
try 12 approach directions around the closing axis. A candidate is kept only if the open gripper
does not cut into the part itself. Each candidate is stored in the CAD frame.

Online, per detection (plan_grasps_pose): estimate the pose, move every candidate into the world,
keep approaches within 40 deg of straight down, check the gripper against the depth image (same
check as the Phase 2 planner), and rank: vertical first, then closest to the part's centre of mass.
When the pose looks unreliable or no candidate is free, that part falls back to the Phase 2 planner.
"""
from pathlib import Path

import numpy as np
import trimesh

from .scene import load_parts, BIN_CENTER, BIN_INNER
from .perception import Collision, height_map, plan_grasps, MAX_OPENING, FINGER_W, PAD_T, TIP_Z, UPPER_T, HAND, HAND_Z

FRICTION = np.deg2rad(15)
N_APPROACH = 12
MAX_TILT = np.deg2rad(40)
MIN_SUPPORT = 0.5  # at least half of each pad must touch the part


def _hull(mesh):
    import open3d as o3d  # open3d's qhull, so scipy is not needed
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces))
    h, _ = m.compute_convex_hull()
    v, f = np.asarray(h.vertices), np.asarray(h.triangles).copy()
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = np.sum(n * (tri.mean(1) - v.mean(0)), 1) < 0  # convex: outward normals point away from the centre
    f[inward] = f[inward][:, ::-1]
    return trimesh.Trimesh(v, f, process=False)


def _support(P, w, density):
    """Fraction of each finger pad (22 x 18 mm) backed by part surface within 3 mm of the contact
    plane; returns the smaller of the two pads. Rejects grasps that pinch an edge or a curved tip."""
    on_pad = (np.abs(P[:, 0]) <= FINGER_W / 2) & (np.abs(P[:, 2]) <= TIP_Z)
    pad_area = FINGER_W * 2 * TIP_Z
    f = [np.sum(on_pad & (np.abs(sgn * P[:, 1] - w / 2) < 0.003)) / (density * pad_area) for sgn in (1, -1)]
    return min(f)


def _self_collides(P, opening):
    """P: part points in the gripper frame (x across, y closing, z approach). True if the open
    gripper (two fingers + hand) overlaps the part."""
    ax, ay, z = np.abs(P[:, 0]), np.abs(P[:, 1]), P[:, 2]
    o = opening / 2
    finger = (ax <= FINGER_W / 2) & (ay >= o) & (ay <= o + UPPER_T) & (z >= -0.055) & (z <= TIP_Z)
    hand = (ax <= HAND[0]) & (ay <= HAND[1]) & (z <= -HAND_Z) & (z >= -HAND_Z - 0.05)
    return bool((finger | hand).any())


class GraspDB:
    def __init__(self, parts_dir, n_pairs=1500, n_dense=6000, seed=0, convex_hull=True):
        self.parts = {}
        rng = np.random.default_rng(seed)
        for p in load_parts(parts_dir):
            mesh = trimesh.load(Path(parts_dir) / p["file"], force="mesh")
            if convex_hull:
                # MuJoCo collides with the convex hull of a mesh geom, so in simulation that is the
                # shape the fingers actually touch. For a real cell, plan on the true mesh instead.
                mesh = _hull(mesh)
            self.parts[p["id"]] = self._build(mesh, n_pairs, n_dense, rng, seed)

    @staticmethod
    def _build(mesh, n_pairs, n_dense, rng, seed):
        dense, _ = trimesh.sample.sample_surface(mesh, n_dense, seed=seed)
        pts, fid = trimesh.sample.sample_surface(mesh, n_pairs, seed=seed + 1)
        nrm = mesh.face_normals[fid]
        density = n_dense / mesh.area  # sample points per m^2
        com = mesh.center_mass if mesh.is_watertight else dense.mean(0)
        cands = []
        for i in range(len(pts)):
            dvec = pts - pts[i]
            w = np.linalg.norm(dvec, axis=1)
            ok = (w > 0.006) & (w < MAX_OPENING - 0.012)
            u = np.zeros_like(dvec)
            u[ok] = dvec[ok] / w[ok, None]
            # finger at p_i pushes along +u, finger at p_j along -u: outward normals oppose that
            ok &= (nrm[i] @ u.T < -np.cos(FRICTION)) & (np.sum(nrm * u, 1) > np.cos(FRICTION))
            for j in np.nonzero(ok)[0]:
                if j > i:
                    cands.append(((pts[i] + pts[j]) / 2, u[j], w[j]))
        rng.shuffle(cands)
        out, seen = [], set()
        for c, y, w in cands:
            key = tuple(np.round(c / 0.005).astype(int)) + tuple(np.round(np.abs(y) * 3).astype(int))
            if key in seen:
                continue  # one closing direction per 5 mm cell is enough
            seen.add(key)
            opening = min(MAX_OPENING + 0.002, w + 0.016)
            ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            z0 = np.cross(y, ref)
            z0 /= np.linalg.norm(z0)
            for k in range(N_APPROACH):
                a = 2 * np.pi * k / N_APPROACH
                z = np.cos(a) * z0 + np.sin(a) * np.cross(y, z0)
                G = np.stack([np.cross(y, z), y, z], axis=1)
                P = (dense - c) @ G
                if not _self_collides(P, opening) and _support(P, w, density) >= MIN_SUPPORT:
                    out.append((c, G, w, opening))
        return {
            "c": np.array([o[0] for o in out]).reshape(-1, 3),
            "G": np.array([o[1] for o in out]).reshape(-1, 3, 3),
            "w": np.array([o[2] for o in out]),
            "opening": np.array([o[3] for o in out]),
            "com": np.asarray(com),
        }


def plan_grasps_pose(dets, depth, cam, d, est, db, rejects=None, allow_tilt=True, min_fitness=0.6, max_violation=0.15,
                     gt_poses=None):
    """Same output format as perception.plan_grasps (best first, 'alts' per part, plus 'source').
    gt_poses: optional {inst: 4x4} to plan with the true pose (upper bound)."""
    col = Collision(height_map(depth, cam, d), cam, d)
    out, fallback = [], []
    max_tilt = MAX_TILT if allow_tilt else np.deg2rad(5)
    for det in dets:
        part = db.parts.get(det["cls"])
        if gt_poses is not None:
            T, why = gt_poses.get(det.get("inst")), "no_gt_pose"
        else:
            r = est.estimate(det["cls"], det["mask"], depth, cam, d) if part is not None else None
            T, why = (r["T"], "") if r else (None, "no_pose")
            if r and (r["fitness"] < min_fitness or r["violation"] > max_violation):
                T, why = None, "bad_pose"
        if T is None or part is None or not len(part["c"]):
            fallback.append(det)
            if rejects is not None:
                rejects.append(why or "no_grasps")
            continue
        R, t = T[:3, :3], T[:3, 3]
        c_w = part["c"] @ R.T + t
        G_w = np.einsum("ij,njk->nik", R, part["G"])
        if np.any(np.abs(t[:2] - BIN_CENTER[:2]) > BIN_INNER[:2] / 2):
            if rejects is not None:
                rejects.append("outside_bin")
            continue
        tilt = np.arccos(np.clip(-G_w[:, 2, 2], -1, 1))  # angle of the approach from straight down
        com_w = R @ part["com"] + t
        dist = np.linalg.norm(c_w - com_w, axis=1)
        keep = np.nonzero(tilt <= max_tilt)[0]
        order = keep[np.lexsort((dist[keep], np.round(tilt[keep] / np.deg2rad(15))))]
        alts, why = [], "no_down_grasp"
        for n in order[:400]:
            G = G_w[n].copy()
            yaw = float(np.arctan2(G[1, 1], G[0, 1]))
            if any(np.linalg.norm(c_w[n] - a["pos"]) < 0.01 and abs(np.sin(yaw - a["yaw"])) < 0.2 for a in alts):
                continue
            why = col.check(c_w[n], G, part["opening"][n])
            if not why:
                alts.append({"G": G, "pos": c_w[n].copy(), "tilt": float(tilt[n]), "yaw": yaw,
                             "width": float(part["w"][n]), "opening": float(part["opening"][n])})
            if len(alts) >= 3:
                break
        if not alts:
            fallback.append(det)
            if rejects is not None:
                rejects.append("pose_" + why)
            continue
        out.append({**{k: det[k] for k in ("cls", "conf", "inst")}, **alts[0], "alts": alts,
                    "z_top": float(t[2]), "source": "pose", "T": T})
    if fallback:
        for g in plan_grasps(fallback, depth, cam, d, rejects, allow_tilt=allow_tilt):
            g["source"] = "fallback"
            out.append(g)
    # highest parts first (pose: part origin height; fallback: top of the seen points), pose grasps before fallback
    out.sort(key=lambda g: (g["source"] == "pose", round(g["z_top"], 2), g["conf"]), reverse=True)
    return out
