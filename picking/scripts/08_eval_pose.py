"""Phase 3: estimate the 6D pose of every detected part and score it against the simulator.

Each scene drops parts into the bin (same cell and camera as Phases 1-2), takes one image,
detects parts (simulator masks or your YOLO model), estimates each part's pose by registering
its CAD model to the masked depth points, and compares with the true pose.

    python scripts/08_eval_pose.py --detector gt --scenes 20
    python scripts/08_eval_pose.py --detector yolo --scenes 20 --weights <best.pt>

Metrics per part (BOP-style):
    ADD-S  mean distance from each posed model point to the closest true-pose model point (mm);
           symmetry-aware, so a part that looks identical when turned is not penalised
    correct  ADD-S < 10% of the part's diameter
    t_err, r_err  plain translation (mm) and rotation (deg) errors (not symmetry-aware)
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.scene import build_scene_xml, load_parts, in_bin  # noqa: E402
from sim.robot import Panda, HOME_Q  # noqa: E402
from sim.perception import Camera, GroundTruthDetector, YoloDetector  # noqa: E402
from sim.pose import PartModels, PoseEstimator, pose_errors, draw_pose  # noqa: E402

OBSERVE_P = np.array([0.30, 0.42, 0.45])
COLORS = [(66, 135, 245), (245, 96, 66), (80, 200, 120), (230, 190, 60), (190, 90, 220), (60, 200, 220)]


def body_pose(d, b):
    T = np.eye(4)
    T[:3, :3] = d.xmat[b].reshape(3, 3)
    T[:3, 3] = d.xpos[b]
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panda", default="assets/franka_emika_panda")
    ap.add_argument("--parts", default="sim_parts")
    ap.add_argument("--detector", choices=["gt", "yolo"], default="gt")
    ap.add_argument("--weights")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--scenes", type=int, default=20)
    ap.add_argument("--num_parts", type=int, default=6)
    ap.add_argument("--min_visible", type=float, default=0.0, help="skip parts with less visible area (pixels)")
    ap.add_argument("--depth_noise", type=float, default=1.0, help="0 = perfect depth, 1 = Kinect-like noise, 2 = double")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_pose")
    a = ap.parse_args()

    run = Path(a.out) / f"{a.detector}_seed{a.seed}"
    (run / "images").mkdir(parents=True, exist_ok=True)
    ids = [p["id"] for p in load_parts(a.parts)]
    rng = np.random.default_rng(a.seed)
    print("sampling part models ...")
    models = PartModels(a.parts)
    est = PoseEstimator(models.models, restarts=a.restarts, seed=a.seed)
    yolo = YoloDetector(a.weights, conf=a.conf) if a.detector == "yolo" else None
    if a.detector == "yolo" and not a.weights:
        ap.error("--detector yolo needs --weights")

    rows = []
    t_start = time.time()
    for s in range(a.scenes):
        inst = list(rng.choice(ids, size=a.num_parts))
        m = mujoco.MjModel.from_xml_path(str(build_scene_xml(a.panda, a.parts, inst, rng, out_name="pose_scene.xml")))
        d = mujoco.MjData(m)
        robot = Panda(m, d)
        q, _ = robot.ik(OBSERVE_P, robot.down_rotation(0.0), q0=HOME_Q)
        robot.set_q(q)
        robot.step(int(2.5 / m.opt.timestep))
        cam, gtdet = Camera(m), GroundTruthDetector(m)
        rgb, depth, seg = cam.capture(d)
        if a.depth_noise:
            # structured-light camera noise model (Nguyen et al. 2012, Kinect):
            # axial sigma = 1.2 mm + 1.9 mm * (z - 0.4 m)^2, plus 2% missing pixels
            sigma = 0.0012 + 0.0019 * (depth - 0.4) ** 2
            depth = depth + rng.normal(0, 1, depth.shape) * sigma * a.depth_noise
            depth[rng.random(depth.shape) < 0.02 * a.depth_noise] = 0.0
        gts = gtdet(rgb, seg)  # one entry per visible part, with its instance id
        dets = gts if yolo is None else yolo(rgb)
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        for k, det in enumerate(dets):
            # match to the true part by mask overlap
            ious = [(det["mask"] & g["mask"]).sum() / max(1, (det["mask"] | g["mask"]).sum()) for g in gts]
            if not ious or max(ious) < 0.5:
                rows.append(dict(scene=s, pred_cls=det["cls"], true_cls="", conf=round(det["conf"], 3), matched=0))
                continue
            g = gts[int(np.argmax(ious))]
            body = m.body(f"inst_{g['inst']}_obj_{g['cls']}").id
            if not in_bin(d.xpos[body]) or g["mask"].sum() < a.min_visible:
                continue
            t0 = time.time()
            r = est.estimate(det["cls"], det["mask"], depth, cam, d)
            dt = time.time() - t0
            row = dict(scene=s, pred_cls=det["cls"], true_cls=g["cls"], conf=round(det["conf"], 3), matched=1,
                       visible_px=int(g["mask"].sum()), time_s=round(dt, 2))
            if r is None:
                row.update(estimated=0)
            else:
                T_gt = body_pose(d, body)
                te, re, add, adds = pose_errors(r["T"], T_gt, models.models[g["cls"]]["pts"])
                diam = models.models[g["cls"]]["diameter"] * 1000
                row.update(estimated=1, t_err_mm=round(te, 1), r_err_deg=round(re, 1), add_mm=round(add, 1),
                           adds_mm=round(adds, 1), diameter_mm=round(diam, 1), correct=int(adds < 0.1 * diam and det["cls"] == g["cls"]),
                           fitness=round(r["fitness"], 3), violation=round(r["violation"], 3))
                draw_pose(vis, r["T"], models.models[det["cls"]]["pts"], cam, d, COLORS[k % len(COLORS)])
            rows.append(row)
        cv2.imwrite(str(run / "images" / f"scene{s:03d}.jpg"), vis)
        cam.r.close()
        done = [r for r in rows if r.get("estimated")]
        acc = np.mean([r["correct"] for r in done]) if done else 0
        print(f"\rscene {s + 1}/{a.scenes}: {len(done)} poses, {acc:.0%} correct", end="", flush=True)
    print()

    keys = ["scene", "pred_cls", "true_cls", "conf", "matched", "visible_px", "estimated", "t_err_mm", "r_err_deg",
            "add_mm", "adds_mm", "diameter_mm", "correct", "fitness", "violation", "time_s"]
    with open(run / "poses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    done = [r for r in rows if r.get("estimated")]
    per = defaultdict(list)
    for r in done:
        per[r["true_cls"]].append(r)
    summary = {
        "detector": a.detector,
        "scenes": a.scenes,
        "depth_noise": a.depth_noise,
        "parts_evaluated": len(done),
        "unmatched_detections": sum(1 for r in rows if not r["matched"]),
        "pose_correct_rate": round(float(np.mean([r["correct"] for r in done])), 3) if done else 0,
        "median_adds_mm": round(float(np.median([r["adds_mm"] for r in done])), 1) if done else None,
        "median_t_err_mm": round(float(np.median([r["t_err_mm"] for r in done])), 1) if done else None,
        "mean_time_s": round(float(np.mean([r["time_s"] for r in done])), 2) if done else None,
        "per_part": {f"part_{c:02d}": {"n": len(v), "correct": round(float(np.mean([r["correct"] for r in v])), 2),
                                        "median_adds_mm": round(float(np.median([r["adds_mm"] for r in v])), 1)}
                     for c, v in sorted(per.items())},
        "wall_time_s": round(time.time() - t_start, 1),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results in {run.resolve()}")


if __name__ == "__main__":
    main()
