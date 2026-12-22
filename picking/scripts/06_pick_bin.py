"""Phase 2: vision-guided bin picking with a Franka Panda in MuJoCo.

Each episode drops random parts into the bin, then loops:
    camera image -> detector masks -> depth -> top-down grasp -> pick -> drop in tray
until the bin is empty or no more grasps are found.

Examples
    # oracle masks from the simulator (tests the robot side alone)
    python scripts/06_pick_bin.py --detector gt --episodes 3
    # your Phase 1 model
    python scripts/06_pick_bin.py --detector yolo --weights ../bin_picking_phase1/runs/bin_picking/v2/weights/best.pt
    # watch it live, or save a video
    python scripts/06_pick_bin.py --detector gt --viewer
    python scripts/06_pick_bin.py --detector gt --episodes 1 --video results/demo.mp4
    # Phase 3b: grasps planned on the CAD model, placed with the estimated 6D pose
    python scripts/06_pick_bin.py --detector gt --planner pose --out results_pose_grasp
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.scene import build_scene_xml, load_parts, in_bin, BIN_CENTER, BIN_INNER, TRAY_CENTER  # noqa: E402
from sim.robot import Panda, HOME_Q  # noqa: E402
from sim.perception import Camera, GroundTruthDetector, YoloDetector, plan_grasps, draw  # noqa: E402

OBSERVE_P = np.array([0.30, 0.42, 0.45])  # arm parked beside the bin, out of the camera view


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pick_untried(grasps, failed):
    """First grasp (and first of its alternative poses) not within 15 mm / 12 deg of a failed one.
    A spot where 2 grasps already failed (within 40 mm, any pose) is skipped until the next shake."""
    for g in grasps:
        if sum(np.linalg.norm(g["pos"][:2] - p[:2]) < 0.04 for p, _, _ in failed) >= 2:
            continue
        for alt in g["alts"]:
            same = any(np.linalg.norm(g["pos"][:2] - p[:2]) < 0.015 and abs(np.sin(alt["yaw"] - y)) < 0.2
                       and abs(alt["tilt"] - t) < 0.1 for p, y, t in failed)
            if not same:
                return {**g, **alt}
    return None


def shake(m, d, bodies, rng, robot):
    """Recovery when nothing is graspable: like a vibrating feeder, nudge the parts in the bin
    towards the middle (away from the walls) with a little randomness, then let them settle."""
    for b in bodies.values():
        if in_bin(d.xpos[b]):
            j = m.body_dofadr[b]
            to_mid = BIN_CENTER[:2] - d.xpos[b][:2]
            d.qvel[j:j + 2] += 1.2 * to_mid + rng.normal(0, 0.12, 2)
            d.qvel[j + 2] += 0.25
            d.qvel[j + 3:j + 6] += rng.normal(0, 2.0, 3)
    robot.step(int(1.5 / m.opt.timestep))


def wait_until_still(m, d, bodies, robot, speed=0.005, max_t=2.0):
    """Let the parts come to rest (all slower than 5 mm/s) before taking a picture, up to 2 s."""
    t = 0.0
    while t < max_t:
        v = max((np.linalg.norm(d.qvel[m.body_dofadr[b]:m.body_dofadr[b] + 3]) for b in bodies.values()), default=0.0)
        if v < speed:
            return
        robot.step(int(0.1 / m.opt.timestep))
        t += 0.1


def part_bodies(m):
    return {m.body(b).name: b for b in range(m.nbody) if m.body(b).name.startswith("inst_")}


def why_left(m, d, cam, det, bodies):
    """Sort the parts still in the bin at the end: hidden (under 150 visible pixels), undetected
    (visible but no detection covers half of it), or detected (seen, but no grasp worked)."""
    rgb, depth, seg = cam.capture(d)
    dets = det(rgb, seg)
    out = {"left_hidden": 0, "left_undetected": 0, "left_detected": 0}
    for n, b in bodies.items():
        if not in_bin(d.xpos[b]):
            continue
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        mask = np.isin(seg, geoms)
        if mask.sum() < 150:
            out["left_hidden"] += 1
        elif any((dt["mask"] & mask).sum() >= 0.5 * mask.sum() for dt in dets):
            out["left_detected"] += 1
        else:
            out["left_undetected"] += 1
    return out


def plan(a, dets, depth, cam, d, rejects, bodies, pose_tools):
    if a.planner == "heuristic":
        gs = plan_grasps(dets, depth, cam, d, rejects, allow_tilt=not a.no_tilt)
        for g in gs:
            g["source"] = "heuristic"
        return gs
    from sim.grasp_pose import plan_grasps_pose
    est, db = pose_tools
    gt_poses = None
    if a.planner == "pose_gt":  # true pose from the simulator: upper bound for the pose planner
        gt_poses = {}
        for n, b in bodies.items():
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
            gt_poses[int(n.split("_")[1])] = T
    return plan_grasps_pose(dets, depth, cam, d, est, db, rejects, allow_tilt=not a.no_tilt, gt_poses=gt_poses)


def demo_frame(overview, hud):
    """Overview camera | what the robot sees (masks, CAD poses, chosen grasp) | status bar."""
    canvas = np.full((520, 1280, 3), 24, np.uint8)
    canvas[:480, :640] = overview
    if hud["panel"] is not None:
        canvas[:480, 640:] = hud["panel"]
    cv2.putText(canvas, "robot view: masks, 6D poses (green), chosen grasp (red)", (650, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, hud["score"], (12, 508), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 200, 255), 2)
    cv2.putText(canvas, hud["msg"], (330, 508), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1)
    return canvas


def run_episode(ep, a, rng, ids, det_fn, writer_rows, img_dir, video, pose_tools=None):
    instances = list(rng.choice(ids, size=a.num_parts))
    xml = build_scene_xml(a.panda, a.parts, instances, rng)
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)

    viewer = None
    if a.viewer:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(m, d)

    vid_r = mujoco.Renderer(m, 480, 640) if video is not None else None
    frame_every = max(1, int(1 / 30 / m.opt.timestep))
    counter = {"n": 0}
    hud = {"panel": None, "msg": "parts falling into the bin", "score": ""}  # for --demo videos

    def on_step(m_, d_):
        counter["n"] += 1
        if counter["n"] % frame_every:
            return
        if viewer is not None:
            viewer.sync()
            if a.realtime:
                time.sleep(1 / 30)
        if vid_r is not None:
            vid_r.update_scene(d_, camera="overview")
            frame = cv2.cvtColor(vid_r.render(), cv2.COLOR_RGB2BGR)
            video.write(demo_frame(frame, hud) if a.demo else frame)

    robot = Panda(m, d, on_step=on_step)
    det = det_fn(m) if callable(det_fn) and not hasattr(det_fn, "model") else det_fn
    cam = Camera(m)
    bodies = part_bodies(m)

    # park the arm, let the parts fall and settle
    q_obs, _ = robot.ik(OBSERVE_P, robot.down_rotation(0.0), q0=HOME_Q)
    robot.set_q(q_obs)
    robot.step(int(2.5 / m.opt.timestep))
    start_in_bin = sum(in_bin(d.xpos[b]) for b in bodies.values())
    hud["score"] = f"bin {ep + 1}   picked 0 / {start_in_bin}"
    a0 = np.arctan2(robot.R_down[1, 1], robot.R_down[0, 1])  # finger axis angle at yaw 0

    attempts = successes = misses_in_row = shakes = 0
    failed = []  # (position, yaw, tilt) of grasps that came up empty
    t0 = d.time
    stop = "max_attempts"  # why the episode ended
    while attempts < a.max_attempts:
        left = [n for n, b in bodies.items() if in_bin(d.xpos[b])]
        if not left:
            stop = "bin_empty"
            break
        wait_until_still(m, d, bodies, robot)
        rgb, depth, seg = cam.capture(d)
        dets = det(rgb, seg)
        rejects = []
        grasps = plan(a, dets, depth, cam, d, rejects, bodies, pose_tools)
        panel = draw(rgb, dets, grasps, cam, d)
        if pose_tools is not None:  # CAD model at each estimated pose
            from sim.pose import draw_pose
            for g in grasps:
                if g.get("T") is not None and g["cls"] in pose_tools[0].models:
                    draw_pose(panel, g["T"], pose_tools[0].models[g["cls"]]["pts"], cam, d, (80, 220, 80))
        cv2.imwrite(str(img_dir / f"ep{ep:02d}_try{attempts:02d}.jpg"), panel)
        hud["panel"] = panel
        hud["msg"] = f"{len(dets)} parts detected, {len(grasps)} with a free grasp"
        if not grasps and shakes < a.max_shakes:
            # recovery: shake the bin (like a vibrating feeder) and look again
            shakes += 1
            hud["msg"] = "no reachable grasp: shaking the bin"
            shake(m, d, bodies, rng, robot)
            writer_rows.append(dict(episode=ep, attempt=attempts, detections=len(dets), pred_cls="", conf="", true_cls="",
                                    success=0, reason="shake:" + "+".join(sorted(set(rejects))), sim_time=round(d.time - t0, 2)))
            print(f"ep {ep}: no reachable grasp ({', '.join(sorted(set(rejects)))}), shaking the bin")
            continue
        if not grasps:
            writer_rows.append(dict(episode=ep, attempt=attempts, detections=len(dets), pred_cls="", conf="",
                                    true_cls="", success=0, reason="no_grasp_found:" + "+".join(sorted(set(rejects))),
                                    sim_time=round(d.time - t0, 2)))
            stop = "no_grasp_after_shakes"
            break

        # best candidate whose pose has not already failed here (same spot, same closing direction)
        g = pick_untried(grasps, failed)
        if g is None:
            if shakes < a.max_shakes:
                shakes += 1
                failed.clear()
                shake(m, d, bodies, rng, robot)
                print(f"ep {ep}: every grasp left has already failed, shaking the bin")
                continue
            writer_rows.append(dict(episode=ep, attempt=attempts, detections=len(dets), pred_cls="", conf="", true_cls="",
                                    success=0, reason="only_failed_grasps_left", sim_time=round(d.time - t0, 2)))
            stop = "only_failed_grasps_left"
            break
        attempts += 1
        # planner gives the gripper frame G (x across, y closing axis, z approach); the Panda hand
        # frame uses the same axes. A parallel gripper is symmetric, so turn it by 180 deg if
        # that keeps the wrist closer to its neutral angle.
        R = g["G"].copy()
        if abs(wrap_pi(np.arctan2(R[1, 1], R[0, 1]) - a0)) > np.pi / 2:
            R[:, :2] *= -1
        approach = R[:, 2]
        z0 = {n: d.xpos[b][2] for n, b in bodies.items()}

        reason = ""
        hud["msg"] = f"grasping part {g['cls']:02d} ({g['source']} grasp, tilt {np.degrees(g['tilt']):.0f} deg)"
        robot.gripper(True, 0.3, width=g["opening"])
        ok = robot.move_to(g["pos"] - 0.12 * approach, R, 1.5)
        ok = ok and robot.move_to(g["pos"], R, 1.0)
        if not ok:
            reason = "ik_failed"
        else:
            robot.gripper(False, 0.8)
            if a.debug:
                snap = mujoco.Renderer(m, 480, 640)
                snap.update_scene(d, camera="overview")
                cv2.imwrite(str(img_dir / f"ep{ep:02d}_try{attempts:02d}_grasp.jpg"), cv2.cvtColor(snap.render(), cv2.COLOR_RGB2BGR))
                snap.close()
            robot.move_to(g["pos"] + [0, 0, 0.25], R, 1.2)
            robot.step(int(0.3 / m.opt.timestep))

        lifted = [n for n, b in bodies.items() if d.xpos[b][2] - z0[n] > 0.12]
        success = bool(lifted) and not reason
        if not reason:
            reason = "ok" if success else ("empty_gripper" if robot.finger_gap() < 0.004 else "slipped")
        true_cls = int(lifted[0].split("_obj_")[1]) if lifted else ""
        if success:
            robot.move_to(TRAY_CENTER + [0, 0, 0.30], robot.down_rotation(0.0), 2.0)
            robot.gripper(True, 0.5)
            successes += 1
            misses_in_row = 0
            hud["msg"], hud["score"] = f"picked part {g['cls']:02d}", f"bin {ep + 1}   picked {successes} / {start_in_bin}"
        else:
            hud["msg"] = f"missed ({reason}), trying another grasp"
            robot.gripper(True, 0.3)
            misses_in_row += 1
            failed.append((g["pos"].copy(), g["yaw"], g["tilt"]))
        robot.move_q(q_obs, 1.5, settle=0.5)

        writer_rows.append(dict(episode=ep, attempt=attempts, detections=len(dets), pred_cls=g["cls"],
                                conf=round(g["conf"], 3), x=round(float(g["pos"][0]), 3), y=round(float(g["pos"][1]), 3),
                                yaw_deg=round(float(np.degrees(g["yaw"])), 1), tilt_deg=round(float(np.degrees(g["tilt"])), 1), source=g["source"], true_cls=true_cls, success=int(success), reason=reason,
                                multi_pick=int(len(lifted) > 1), sim_time=round(d.time - t0, 2)))
        print(f"ep {ep} try {attempts:2d}: part {g['cls']:02d} conf {g['conf']:.2f} at ({g['pos'][0]:.3f}, {g['pos'][1]:.3f}) "
              f"yaw {np.degrees(g['yaw']):4.0f} tilt {np.degrees(g['tilt']):3.0f} deg [{g['source']}] -> {reason}"
              + (f" (lifted {len(lifted)})" if len(lifted) > 1 else ""))
        if misses_in_row >= 3:
            if shakes < a.max_shakes:
                misses_in_row = 0
                shakes += 1
                failed.clear()
                shake(m, d, bodies, rng, robot)
                print(f"ep {ep}: 3 misses in a row, shaking the bin")
            else:
                stop = "misses_after_shakes"
                break

    remaining = sum(in_bin(d.xpos[b]) for b in bodies.values())
    left_why = why_left(m, d, cam, det, bodies)
    if viewer is not None:
        viewer.close()
    return dict(episode=ep, parts_in_bin=int(start_in_bin), attempts=attempts, successes=successes,
                remaining=int(remaining), stop=stop, shakes=shakes, **left_why, sim_time=round(d.time - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panda", default="assets/franka_emika_panda")
    ap.add_argument("--parts", default="sim_parts")
    ap.add_argument("--detector", choices=["gt", "yolo"], default="gt")
    ap.add_argument("--weights", help="YOLO best.pt from Phase 1 (for --detector yolo)")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--num_parts", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max_attempts", type=int, default=20)
    ap.add_argument("--no_tilt", action="store_true", help="vertical grasps only (the first Phase 2 baseline)")
    ap.add_argument("--max_shakes", type=int, default=3, help="bin shakes allowed per episode when stuck")
    ap.add_argument("--planner", choices=["heuristic", "pose", "pose_gt"], default="heuristic",
                    help="heuristic = Phase 2 mask+depth planner; pose = CAD grasps placed with the estimated 6D pose; "
                         "pose_gt = same with the true pose (upper bound)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    ap.add_argument("--realtime", action="store_true", help="slow the viewer to real time")
    ap.add_argument("--debug", action="store_true", help="save an overview image at each grasp")
    ap.add_argument("--video", help="save an mp4 from the overview camera")
    ap.add_argument("--demo", action="store_true", help="with --video: side-by-side overview + robot view with masks, poses and status")
    a = ap.parse_args()

    tag = a.detector if a.planner == "heuristic" else f"{a.detector}_{a.planner}"
    run = Path(a.out) / f"{tag}_seed{a.seed}"
    img_dir = run / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ids = [p["id"] for p in load_parts(a.parts)]
    rng = np.random.default_rng(a.seed)

    if a.detector == "yolo":
        if not a.weights:
            ap.error("--detector yolo needs --weights")
        det_fn = YoloDetector(a.weights, conf=a.conf)
    else:
        det_fn = GroundTruthDetector

    pose_tools = None
    if a.planner != "heuristic":
        from sim.pose import PartModels, PoseEstimator  # needs open3d
        from sim.grasp_pose import GraspDB
        print("building grasp candidates on the CAD models (about 20 s) ...")
        pose_tools = (PoseEstimator(PartModels(a.parts).models, seed=a.seed), GraspDB(a.parts))

    video = None
    if a.video:
        Path(a.video).parent.mkdir(parents=True, exist_ok=True)
        video = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 520) if a.demo else (640, 480))

    rows, eps = [], []
    wall = time.time()
    for ep in range(a.episodes):
        # each bin gets its own random stream, so bin k holds the same parts in every run (paired comparison)
        eps.append(run_episode(ep, a, np.random.default_rng([a.seed, ep]), ids, det_fn, rows, img_dir, video, pose_tools))
        print("episode", eps[-1])
    if video is not None:
        video.release()

    with open(run / "attempts.csv", "w", newline="") as f:
        keys = ["episode", "attempt", "detections", "pred_cls", "conf", "x", "y", "yaw_deg", "tilt_deg", "source", "true_cls", "success", "reason", "multi_pick", "sim_time"]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    att = sum(e["attempts"] for e in eps)
    suc = sum(e["successes"] for e in eps)
    tried = [r for r in rows if r.get("pred_cls") != "" and r["success"]]
    cls_ok = sum(1 for r in tried if r["pred_cls"] == r["true_cls"])
    summary = {
        "detector": a.detector,
        "planner": a.planner,
        "episodes": len(eps),
        "attempts": att,
        "successes": suc,
        "grasp_success_rate": round(suc / att, 3) if att else 0.0,
        "bin_clearance": round(suc / max(1, sum(e["parts_in_bin"] for e in eps)), 3),  # picked / parts in bin
        "class_correct_on_success": round(cls_ok / len(tried), 3) if tried else None,
        "picks_per_minute_sim": round(60 * suc / max(1e-6, sum(e["sim_time"] for e in eps)), 2),
        "success_by_source": {s: f"{sum(r['success'] for r in rows if r.get('source') == s)}/{sum(1 for r in rows if r.get('source') == s)}"
                              for s in sorted({r.get("source") for r in rows if r.get("source")})},
        "wall_time_s": round(time.time() - wall, 1),
        "per_episode": eps,
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_episode"}, indent=2))
    print(f"results in {run.resolve()}")


if __name__ == "__main__":
    main()
