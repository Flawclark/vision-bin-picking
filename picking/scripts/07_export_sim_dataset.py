"""Optional: export MuJoCo bin images with YOLO segmentation labels.

Use it if the Phase 1 model struggles on MuJoCo images (a sim-to-sim gap: MuJoCo renders
look simpler than BlenderProc). Labels come free from the simulator's segmentation buffer.

    python scripts/07_export_sim_dataset.py --scenes 200 --out data/mujoco_yolo
    python ../bin_picking_phase1/scripts/03_train_yolo.py --data data/mujoco_yolo/data.yaml ...
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim.scene import build_scene_xml, load_parts, IMG_W, IMG_H  # noqa: E402
from sim.robot import Panda, HOME_Q  # noqa: E402
from sim.perception import Camera, GroundTruthDetector  # noqa: E402

OBSERVE_P = np.array([0.30, 0.42, 0.45])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panda", default="assets/franka_emika_panda")
    ap.add_argument("--parts", default="sim_parts")
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--min_parts", type=int, default=6)
    ap.add_argument("--max_parts", type=int, default=16)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/mujoco_yolo")
    a = ap.parse_args()

    ids = [p["id"] for p in load_parts(a.parts)]
    cls_of = {pid: i for i, pid in enumerate(ids)}
    out = Path(a.out)
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    for k in range(a.scenes):
        split = "val" if rng.random() < a.val_frac else "train"
        inst = list(rng.choice(ids, size=rng.integers(a.min_parts, a.max_parts + 1)))
        m = mujoco.MjModel.from_xml_path(str(build_scene_xml(a.panda, a.parts, inst, rng, out_name="export_scene.xml")))
        d = mujoco.MjData(m)
        # random light strength and floor tint for some variety
        m.light_diffuse[:] *= rng.uniform(0.6, 1.4)
        m.mat_rgba[m.material("bin").id, :3] = rng.uniform(0.05, 0.8, 3)
        robot = Panda(m, d)
        q, _ = robot.ik(OBSERVE_P, robot.down_rotation(0.0), q0=HOME_Q)
        robot.set_q(q)
        robot.step(int(2.5 / m.opt.timestep))
        cam, gt = Camera(m), GroundTruthDetector(m)
        rgb, _, seg = cam.capture(d)
        lines = []
        for det in gt(rgb, seg):
            cnts, _ = cv2.findContours(det["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
            if len(c) < 3:
                continue
            c[:, 0] /= IMG_W
            c[:, 1] /= IMG_H
            lines.append(f"{cls_of[det['cls']]} " + " ".join(f"{v:.5f}" for v in c.ravel()))
        name = f"mj_{k:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        cam.r.close()
        print(f"\r{k + 1}/{a.scenes} scenes", end="", flush=True)

    names = "\n".join(f"  {i}: part_{pid:02d}" for pid, i in cls_of.items())
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    print(f"\nwrote {out.resolve()}")


if __name__ == "__main__":
    main()
