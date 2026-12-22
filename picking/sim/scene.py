"""Build the MuJoCo bin-picking cell: Panda arm, bin, parts, camera.

Frame conventions (metres, world z up):
  * Robot base at the origin, facing +x.
  * Bin centred at BIN_CENTER, inner size 400 x 300 x 150 mm (long side along y).
  * Camera looks straight down at the bin from CAM_HEIGHT, with the same intrinsics as
    Phase 1: 640 x 480, fx = fy = 615, cx = 320, cy = 240.
  * Drop tray for picked parts at TRAY_CENTER, outside the camera view.
"""
import json
import math
from pathlib import Path

import numpy as np

IMG_W, IMG_H, FX = 640, 480, 615.0
FOVY_DEG = math.degrees(2 * math.atan(IMG_H / 2 / FX))  # 42.6 deg, matches fy = 615

BIN_CENTER = np.array([0.50, 0.0, 0.0])
BIN_INNER = np.array([0.30, 0.40, 0.15])  # x, y, z (300 mm along x, 400 mm along y)
WALL = 0.01
CAM_HEIGHT = 0.95
TRAY_CENTER = np.array([0.10, -0.50, 0.0])


def load_parts(parts_dir):
    meta = json.loads((Path(parts_dir) / "parts.json").read_text())
    return meta["parts"]


def _bin_xml():
    cx, cy, _ = BIN_CENTER
    hx, hy, hz = BIN_INNER / 2
    t = WALL / 2
    g = [f'<geom name="bin_floor" type="box" size="{hx + WALL} {hy + WALL} {t}" pos="{cx} {cy} {t}" material="bin"/>']
    z = 2 * t + hz
    g.append(f'<geom name="bin_wall_xp" type="box" size="{t} {hy + WALL} {hz}" pos="{cx + hx + t} {cy} {z}" material="bin"/>')
    g.append(f'<geom name="bin_wall_xn" type="box" size="{t} {hy + WALL} {hz}" pos="{cx - hx - t} {cy} {z}" material="bin"/>')
    g.append(f'<geom name="bin_wall_yp" type="box" size="{hx} {t} {hz}" pos="{cx} {cy + hy + t} {z}" material="bin"/>')
    g.append(f'<geom name="bin_wall_yn" type="box" size="{hx} {t} {hz}" pos="{cx} {cy - hy - t} {z}" material="bin"/>')
    return "\n    ".join(g)


def _tray_xml():
    x, y, _ = TRAY_CENTER
    return "\n    ".join([
        f'<geom name="tray_floor" type="box" size="0.12 0.10 0.005" pos="{x} {y} 0.005" rgba="0.3 0.3 0.35 1"/>',
        f'<geom name="tray_w1" type="box" size="0.005 0.10 0.03" pos="{x + 0.125} {y} 0.03" rgba="0.3 0.3 0.35 1"/>',
        f'<geom name="tray_w2" type="box" size="0.005 0.10 0.03" pos="{x - 0.125} {y} 0.03" rgba="0.3 0.3 0.35 1"/>',
        f'<geom name="tray_w3" type="box" size="0.12 0.005 0.03" pos="{x} {y + 0.105} 0.03" rgba="0.3 0.3 0.35 1"/>',
        f'<geom name="tray_w4" type="box" size="0.12 0.005 0.03" pos="{x} {y - 0.105} 0.03" rgba="0.3 0.3 0.35 1"/>',
    ])


def build_scene_xml(panda_dir, parts_dir, instances, rng, out_name="bin_scene.xml"):
    """Write the scene XML next to panda.xml (so its mesh paths resolve) and return its path.

    instances: list of part ids to drop into the bin (repeats allowed).
    Each instance becomes a free body named inst_<k>_obj_<id>.
    """
    panda_dir = Path(panda_dir).resolve()
    parts_dir = Path(parts_dir).resolve()
    parts = {p["id"]: p for p in load_parts(parts_dir)}

    meshes = "\n    ".join(
        f'<mesh name="mesh_obj_{pid}" file="{(parts_dir / p["file"]).as_posix()}"/>' for pid, p in parts.items()
    )
    # Light grey, slightly varied, like the texture-less T-LESS parts.
    bodies = []
    hx, hy, _ = BIN_INNER / 2 - 0.04
    for k, pid in enumerate(instances):
        layer, slot = divmod(k, 6)
        sx = BIN_CENTER[0] + rng.uniform(-hx, hx)
        sy = BIN_CENTER[1] + rng.uniform(-hy, hy)
        sz = 0.20 + 0.07 * layer + 0.01 * slot
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        grey = rng.uniform(0.72, 0.88)
        bodies.append(
            f'<body name="inst_{k}_obj_{pid}" pos="{sx:.4f} {sy:.4f} {sz:.4f}" quat="{q[0]:.4f} {q[1]:.4f} {q[2]:.4f} {q[3]:.4f}">\n'
            f'      <freejoint name="inst_{k}_free"/>\n'
            # condim 6 = sliding + torsional + rolling friction. With condim 4 the rolling value (0.001)
            # was ignored and round parts such as T-LESS 01 kept rolling for many seconds.
            f'      <geom name="inst_{k}_geom" type="mesh" mesh="mesh_obj_{pid}" density="1200" '
            f'friction="1.0 0.02 0.001" condim="6" rgba="{grey:.2f} {grey:.2f} {grey * 0.97:.2f} 1"/>\n'
            f'    </body>'
        )

    cam_pos = BIN_CENTER + np.array([0, 0, CAM_HEIGHT])
    xml = f"""<mujoco model="bin_picking_cell">
  <include file="panda.xml"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="{IMG_W}" offheight="{IMG_H}"/>
    <headlight ambient="0.25 0.25 0.25" diffuse="0.25 0.25 0.25" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.55 0.55 0.58" rgb2="0.48 0.48 0.5" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <material name="bin" rgba="0.12 0.28 0.6 1" specular="0.1"/>
    {meshes}
  </asset>
  <worldbody>
    <light pos="0.5 0.3 1.6" dir="0 -0.2 -1" diffuse="0.45 0.45 0.45" castshadow="true"/>
    <light pos="0.2 -0.6 1.4" dir="0.2 0.4 -1" diffuse="0.2 0.2 0.2" castshadow="false"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="floor"/>
    <camera name="bin_cam" pos="{cam_pos[0]} {cam_pos[1]} {cam_pos[2]}" xyaxes="0 -1 0 1 0 0" fovy="{FOVY_DEG:.4f}"/>
    <camera name="overview" pos="1.45 0.85 0.95" xyaxes="-0.5 0.866 0 -0.35 -0.2 0.915" fovy="50"/>
    {_bin_xml()}
    {_tray_xml()}
    {chr(10).join('    ' + b for b in bodies)}
  </worldbody>
</mujoco>
"""
    path = panda_dir / out_name
    path.write_text(xml)
    return path


def in_bin(pos, margin=0.0):
    d = np.abs(pos[:2] - BIN_CENTER[:2])
    return d[0] < BIN_INNER[0] / 2 + margin and d[1] < BIN_INNER[1] / 2 + margin and pos[2] < BIN_INNER[2] + 0.1
