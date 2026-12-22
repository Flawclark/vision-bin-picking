"""Camera capture, detectors (ground truth or YOLO), and top-down grasp planning."""
import re

import cv2
import numpy as np
import mujoco

from .scene import IMG_W, IMG_H, FX, BIN_CENTER, BIN_INNER, WALL

CX, CY = IMG_W / 2, IMG_H / 2
MAX_OPENING = 0.078  # Panda fingers open to 80 mm


class Camera:
    def __init__(self, model, name="bin_cam"):
        self.m = model
        self.cam = model.camera(name).id
        self.name = name
        self.r = mujoco.Renderer(model, IMG_H, IMG_W)

    def capture(self, d):
        r = self.r
        r.update_scene(d, camera=self.name)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera=self.name)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=self.name)
        seg = r.render()[..., 0].copy()  # geom id per pixel (-1 = none)
        r.disable_segmentation_rendering()
        return rgb, depth, seg

    def pixels_to_world(self, d, us, vs, depth):
        """Back-project pixels (OpenCV convention) with metric depth to world points."""
        z = depth[vs, us]
        x = (us - CX) * z / FX
        y = (vs - CY) * z / FX
        p_cam = np.stack([x, -y, -z], axis=1)  # MuJoCo camera: x right, y up, looks along -z
        R = d.cam_xmat[self.cam].reshape(3, 3)
        return p_cam @ R.T + d.cam_xpos[self.cam]


# ---------------------------------------------------------------- detectors
class GroundTruthDetector:
    """Oracle: perfect masks from the simulator's segmentation buffer."""

    def __init__(self, model):
        self.geom2inst = {}
        for g in range(model.ngeom):
            name = model.geom(g).name
            mt = re.match(r"inst_(\d+)_geom", name or "")
            if mt:
                body = model.body(model.geom_bodyid[g]).name
                self.geom2inst[g] = (int(mt.group(1)), int(body.split("_obj_")[1]))

    def __call__(self, rgb, seg):
        dets = []
        for g, (inst, pid) in self.geom2inst.items():
            mask = seg == g
            if mask.sum() > 150:
                dets.append({"mask": mask, "cls": pid, "conf": 1.0, "inst": inst})
        return dets


class YoloDetector:
    """The Phase 1 segmentation model. Class names part_XX -> part id XX."""

    def __init__(self, weights, conf=0.4, imgsz=640):
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.ids = {i: int(re.sub(r"\D", "", n) or i) for i, n in self.model.names.items()}

    def predict(self, rgb):
        """Run the network. Returns polygons (pixel xy), confidences and class indices."""
        res = self.model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        if res.masks is None:
            return [], [], []
        return list(res.masks.xy), res.boxes.conf.cpu().numpy().tolist(), res.boxes.cls.cpu().numpy().astype(int).tolist()

    def to_dets(self, polys, confs, clss):
        dets = []
        for poly, c, k in zip(polys, confs, clss):
            if len(poly) < 3:
                continue
            mask = np.zeros((IMG_H, IMG_W), np.uint8)
            cv2.fillPoly(mask, [np.asarray(poly).astype(np.int32)], 1)
            if mask.sum() > 150:
                dets.append({"mask": mask.astype(bool), "cls": self.ids[int(k)], "conf": float(c), "inst": None})
        return dets

    def __call__(self, rgb, seg=None):
        return self.to_dets(*self.predict(rgb))


# ---------------------------------------------------------------- grasp planning
def height_map(depth, cam, d):
    """World xyz for every pixel (the surface the camera sees)."""
    vs, us = np.mgrid[0:IMG_H, 0:IMG_W]
    return cam.pixels_to_world(d, us.ravel(), vs.ravel(), depth).reshape(IMG_H, IMG_W, 3)


# Gripper frame G (TCP = centre of the finger pads): x across the fingers, y = closing axis,
# z = approach direction (points from the hand towards the fingertips, i.e. down for a vertical grasp).
# Sizes measured from the Menagerie Panda hand meshes.
FINGER_W = 0.022            # finger width (x)
PAD_T, TIP_Z = 0.012, 0.009 # pad thickness (y); fingertip is 9 mm past the TCP
UPPER_T = 0.025             # thicker upper finger (y), from 9 mm above the TCP up to the hand
HAND = (0.033, 0.104)       # hand half-size (x, y)
HAND_Z = 0.037              # hand underside is 37 mm above the TCP
TILTS = (0.0, 0.30, -0.30, 0.50, -0.50)  # rad, tried when a vertical grasp collides


def _grid(x0, x1, y0, y1, z0, z1, step=0.006):
    xs = np.arange(x0, x1 + 1e-9, step) if x1 > x0 else np.array([x0])
    ys = np.arange(y0, y1 + 1e-9, step) if y1 > y0 else np.array([y0])
    zs = np.arange(z0, z1 + 1e-9, step) if z1 > z0 else np.array([z0])
    return np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1).reshape(-1, 3)


def gripper_points(opening):
    """Sample points on the open gripper in frame G. Returns (points, part) with part 0 = fingers, 1 = hand."""
    fx = FINGER_W / 2
    pts, part = [], []
    for sgn in (1, -1):
        o = opening / 2
        pad = _grid(-fx, fx, o, o + PAD_T, -0.009, TIP_Z)
        up = _grid(-fx, fx, o, o + UPPER_T, -0.055, -0.009)
        for q in (pad, up):
            q = q.copy()
            q[:, 1] *= sgn
            pts.append(q)
            part.append(np.zeros(len(q), int))
    hand = _grid(-HAND[0], HAND[0], -HAND[1], HAND[1], -HAND_Z - 0.05, -HAND_Z, step=0.008)
    pts.append(hand)
    part.append(np.ones(len(hand), int))
    return np.vstack(pts), np.concatenate(part)


def gripper_frame(yaw, tilt=0.0, tilt_about="x"):
    """World rotation of G: closing axis at angle yaw in the xy plane, approach tilted by `tilt`
    about the gripper's own x (tilts along the closing axis) or y (tilts across it)."""
    c, s_ = np.cos(yaw), np.sin(yaw)
    y = np.array([c, s_, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    x = np.cross(y, z)
    G = np.stack([x, y, z], axis=1)
    ct, st = np.cos(tilt), np.sin(tilt)
    if tilt_about == "x":
        Rt = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    else:
        Rt = np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]])
    return G @ Rt


class Collision:
    """Checks gripper points against the surface seen by the top-down camera."""

    def __init__(self, hm, cam, d):
        self.hm = hm
        self.Rc = d.cam_xmat[cam.cam].reshape(3, 3).copy()
        self.pc = d.cam_xpos[cam.cam].copy()
        self.cache = {}

    def surface_z(self, w):
        pc = (w - self.pc) @ self.Rc
        zc = -pc[:, 2]
        u = np.round(CX + FX * pc[:, 0] / zc).astype(int)
        v = np.round(CY - FX * pc[:, 1] / zc).astype(int)
        ok = (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
        z = np.full(len(w), -1.0)
        z[ok] = self.hm[v[ok], u[ok], 2]
        return z

    def check(self, pos, G, opening, approach=0.10):
        """'' if free, else 'finger_collision' / 'hand_collision'. Checks the final pose and
        two poses back along the approach path."""
        key = round(opening, 3)
        if key not in self.cache:
            self.cache[key] = gripper_points(opening)
        P, part = self.cache[key]
        for back in (0.0, approach / 2, approach):
            w = pos + (P - np.array([0, 0, back])) @ G.T
            hit = w[:, 2] < self.surface_z(w) + 0.002
            hit |= w[:, 2] < WALL + 0.001  # never below the bin floor
            if hit.any():
                return "hand_collision" if part[hit].max() == 1 else "finger_collision"
        return ""


def plan_grasps(dets, depth, cam, d, rejects=None, allow_tilt=True):
    """Turn each mask into a parallel-jaw grasp. Returns candidates, best first.

    Recipe: back-project mask pixels -> 3D points. The grasp height is 25 mm below the top of
    the part; the grasp is centred on the part's top surface and the fingers close across the narrow side
    of the cross-section ABOVE that height (min-area rectangle), so a part that is wide at its base but narrow at the top can
    still be picked. Each candidate pose (closing direction turned up to +-30 deg, then tilted
    up to ~30 deg away from walls/neighbours) is checked by sampling points on the open gripper
    against the depth image. Ranked by height, then detector confidence.
    """
    floor_z = WALL
    col = Collision(height_map(depth, cam, d), cam, d)
    out = []
    for det in dets:
        m = cv2.erode(det["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        vs, us = np.nonzero(m)
        if len(us) < 50:
            continue
        pts = cam.pixels_to_world(d, us, vs, depth)
        pts = pts[(pts[:, 2] > floor_z - 0.005) & (pts[:, 2] < BIN_INNER[2] + 0.1)]
        if len(pts) < 50:
            continue
        z_top = np.percentile(pts[:, 2], 97)
        z_grasp = max(z_top - min(0.025, 0.6 * (z_top - floor_z)), floor_z + 0.012)
        sect = pts[pts[:, 2] > z_grasp - 0.004]  # what lies between the fingers
        if len(sect) < 20:
            sect = pts
        (rx, ry), (rw, rh), ang = cv2.minAreaRect((sect[:, :2] * 1000).astype(np.float32))
        ang = np.deg2rad(ang)
        if rw <= rh:
            width, length, yaw = rw / 1000, rh / 1000, ang
        else:
            width, length, yaw = rh / 1000, rw / 1000, ang + np.pi / 2
        top = pts[pts[:, 2] > z_top - 0.015]
        centre = np.median(top[:, :2], axis=0)  # middle of the top surface
        if np.any(np.abs(centre - BIN_CENTER[:2]) > BIN_INNER[:2] / 2):
            if rejects is not None:
                rejects.append("outside_bin")  # e.g. a part that bounced out onto the floor
            continue
        pos = np.array([centre[0], centre[1], z_grasp])

        turns = (0.0, 0.26, -0.26, 0.52, -0.52)
        options = [(yaw + t, width / np.cos(t)) for t in turns]
        if length < MAX_OPENING - 0.008:
            options += [(yaw + np.pi / 2 + t, length / np.cos(t)) for t in turns]
        tilts = [(0.0, "x")] + ([(t, ax) for t in TILTS[1:] for ax in ("x", "y")] if allow_tilt else [])

        # collect up to 3 collision-free poses per part (vertical first), so that a failed grasp
        # can be retried differently instead of repeating the same pose
        alts, why = [], "too_wide"
        for tilt, axis in tilts:
            for y_, w_ in options:
                if w_ > MAX_OPENING - 0.008:
                    continue
                if any(abs(np.sin(y_ - a["yaw"])) < 0.2 and abs(tilt - a["tilt"]) < 0.1 for a in alts):
                    continue  # too similar to a pose we already have
                opening = min(MAX_OPENING + 0.002, w_ + 0.016)
                G = gripper_frame(y_, tilt, axis)
                why = col.check(pos, G, opening)
                if not why:
                    alts.append({"G": G, "tilt": float(tilt), "yaw": float(y_), "width": float(w_), "opening": float(opening)})
                if len(alts) >= 3:
                    break
            if len(alts) >= 3:
                break
        if not alts:
            if rejects is not None:
                rejects.append(why)
            continue
        out.append({
            **{k: det[k] for k in ("cls", "conf", "inst")}, **alts[0],
            "pos": pos, "alts": alts, "z_top": float(z_top), "length": float(length),
        })
    out.sort(key=lambda g: (round(g["z_top"], 2), g["conf"]), reverse=True)
    return out


def draw(rgb, dets, grasps, cam, d):
    """Overlay masks and the chosen grasp for logging."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    rng = np.random.default_rng(0)
    for det in dets:
        col = rng.integers(60, 255, 3).tolist()
        cnts, _ = cv2.findContours(det["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, col, 2)
        if cnts:
            x, y, _, _ = cv2.boundingRect(cnts[0])
            cv2.putText(img, f"{det['cls']:02d} {det['conf']:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    if grasps:
        g = grasps[0]
        R = d.cam_xmat[cam.cam].reshape(3, 3)

        def proj(p):
            pc = R.T @ (p - d.cam_xpos[cam.cam])
            return int(CX + FX * pc[0] / -pc[2]), int(CY - FX * pc[1] / -pc[2])

        a = np.array([np.cos(g["yaw"]), np.sin(g["yaw"]), 0]) * (g["width"] / 2 + 0.01)
        p0, p1 = proj(g["pos"] - a), proj(g["pos"] + a)
        cv2.line(img, p0, p1, (0, 0, 255), 3)
        cv2.circle(img, proj(g["pos"]), 4, (0, 255, 255), -1)
    return img
