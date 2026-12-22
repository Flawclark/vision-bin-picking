import blenderproc as bproc  # noqa: E402  (BlenderProc rule: this import must be the very first line)

"""Step 2: render synthetic bin-picking images with perfect labels.

Each scene: a plastic bin, 8-20 parts dropped in with physics, a top-down camera
(like a real bin-picking cell) and randomized lights, colours and floor.
Output is in BOP format (RGB, depth, masks, 6D poses), which Phases 2-4 reuse.

Run (T-LESS parts):
    blenderproc run scripts/01_generate_bin_scenes.py --bop_parent data/bop --out data/synthetic --num_scenes 20

Run (your own NX parts, after scripts/00_prepare_custom_parts.py):
    blenderproc run scripts/01_generate_bin_scenes.py --custom_parts data/custom_parts --out data/synthetic_custom

Look at the images while it runs: data/synthetic/bop_data/<dataset>/train_pbr/000000/rgb/
Speed: roughly 1-3 s per image on a laptop RTX GPU, so 500 scenes x 5 views is an overnight run.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--bop_parent", default="data/bop", help="folder that contains tless/models_cad")
ap.add_argument("--obj_ids", type=int, nargs="+", default=[1, 5, 11, 19, 25, 29],
                help="T-LESS part ids to use (1-30). Start with a few, add more later.")
ap.add_argument("--custom_parts", default=None,
                help="folder made by 00_prepare_custom_parts.py (overrides T-LESS)")
ap.add_argument("--out", default="data/synthetic")
ap.add_argument("--num_scenes", type=int, default=20, help="20 for a smoke test, 500-2000 for real training")
ap.add_argument("--views", type=int, default=5, help="camera views rendered per scene")
ap.add_argument("--min_parts", type=int, default=8)
ap.add_argument("--max_parts", type=int, default=20)
ap.add_argument("--copies_per_part", type=int, default=4, help="max instances of one part type in a scene")
ap.add_argument("--cc_textures", default=None, help="optional: folder from `blenderproc download cc_textures`")
ap.add_argument("--distractors", type=int, default=6,
                help="max non-target objects per scene (other T-LESS parts + random shapes). 0 = off")
ap.add_argument("--min_elevation", type=float, default=55,
                help="lowest camera angle above the table in degrees (90 = straight down)")
ap.add_argument("--samples", type=int, default=50, help="render quality (Cycles samples). 50 is plenty.")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
np.random.seed(args.seed)

# ---------------------------------------------------------------- camera
# Same intrinsics as a typical RGB-D camera (Intel RealSense D435 class, 640x480).
# Phase 2 uses the SAME numbers for the PyBullet camera, so the detector transfers.
W, H = 640, 480
K = np.array([[615.0, 0.0, 320.0],
              [0.0, 615.0, 240.0],
              [0.0, 0.0, 1.0]])

bproc.init()
bproc.camera.set_intrinsics_from_K_matrix(K, W, H)

# Windows fix: BlenderProc's BOP writer splits folder paths on "/" only, which breaks with
# Windows "\" paths ("'000000' is not in list"). Give the writer a glob that returns "/" paths.
if os.name == "nt":
    import glob as _glob
    import types as _types
    import blenderproc.python.writer.BopWriterUtility as _bop_writer

    _bop_writer.glob = _types.SimpleNamespace(
        glob=lambda pattern, *a, **k: [p.replace("\\", "/") for p in _glob.glob(pattern, *a, **k)])

    # Windows fix 2: the writer computes masks in a multiprocessing Pool. On Windows the worker
    # processes re-run this script outside Blender and crash ("No module named 'blenderproc'").
    # Run that work in this process instead (a bit slower, same result).
    class _SerialPool:
        def __init__(self, processes=None, initializer=None, initargs=()):
            for name in ("renderer", "renderer_large"):  # free the previous scene's renderers
                old = getattr(_bop_writer, name, None)
                if old is not None:
                    try:
                        old.delete()
                    except Exception:
                        pass
            if initializer is not None:
                initializer(*initargs)

        def map(self, func, iterable):
            return [func(x) for x in iterable]

        def close(self):
            pass

        def join(self):
            pass

    _bop_writer.Pool = _SerialPool

# ---------------------------------------------------------------- parts
if args.custom_parts:
    dataset_name = "custom"
    with open(os.path.join(args.custom_parts, "parts.json")) as f:
        part_files = json.load(f)  # {"1": "bracket.ply", ...}
    pool = []
    for obj_id, fname in part_files.items():
        base = bproc.loader.load_obj(os.path.join(args.custom_parts, fname))[0]
        base.set_cp("category_id", int(obj_id))
        base.set_cp("bop_dataset_name", dataset_name)
        pool.append(base)
        for _ in range(args.copies_per_part - 1):
            pool.append(base.duplicate())
    obj_ids = sorted(int(k) for k in part_files)
else:
    dataset_name = "tless"
    obj_ids = sorted(args.obj_ids)
    repeated_ids = [i for i in obj_ids for _ in range(args.copies_per_part)]
    pool = bproc.loader.load_bop_objs(bop_dataset_path=os.path.join(args.bop_parent, "tless"),
                                      model_type="cad", obj_ids=repeated_ids, object_model_unit="mm")

# Distractors: objects that are NOT labelled. They teach the model that "a white blob"
# is not automatically one of our parts (real images contain other objects and clutter).
distractors = []
if args.distractors > 0:
    if not args.custom_parts:
        other_ids = [i for i in range(1, 31) if i not in obj_ids]
        if other_ids:
            distractors += bproc.loader.load_bop_objs(bop_dataset_path=os.path.join(args.bop_parent, "tless"),
                                                      model_type="cad", obj_ids=other_ids, object_model_unit="mm")
    for shape in ["CUBE", "CYLINDER", "SPHERE", "CONE", "CUBE", "CYLINDER"]:
        d = bproc.object.create_primitive(shape, scale=list(np.random.uniform(0.01, 0.04, size=3)))
        d.add_material(bproc.material.create("distractor_material"))
        distractors.append(d)

FAR_AWAY = [0, 0, -10]  # parking spot for parts not used in the current scene
for obj in pool + distractors:
    obj.set_shading_mode("auto")
    if not obj.get_materials():
        obj.add_material(bproc.material.create("part_material"))
    obj.hide(True)
    obj.set_location(FAR_AWAY)

# ---------------------------------------------------------------- bin + floor
BIN_L, BIN_W, BIN_H, WALL = 0.40, 0.30, 0.15, 0.01  # metres (inner size of a small KLT-style bin)


def box(size, loc):
    """Cube primitive: Blender cubes are 2 m wide, so scale = half size."""
    return bproc.object.create_primitive("CUBE", scale=[s / 2 for s in size], location=loc)


bin_parts = [
    box([BIN_L + 2 * WALL, BIN_W + 2 * WALL, WALL], [0, 0, -WALL / 2]),                  # floor
    box([WALL, BIN_W + 2 * WALL, BIN_H], [BIN_L / 2 + WALL / 2, 0, BIN_H / 2]),          # +x wall
    box([WALL, BIN_W + 2 * WALL, BIN_H], [-BIN_L / 2 - WALL / 2, 0, BIN_H / 2]),         # -x wall
    box([BIN_L, WALL, BIN_H], [0, BIN_W / 2 + WALL / 2, BIN_H / 2]),                     # +y wall
    box([BIN_L, WALL, BIN_H], [0, -BIN_W / 2 - WALL / 2, BIN_H / 2]),                    # -y wall
]
bin_material = bproc.material.create("bin_material")
for p in bin_parts:
    p.replace_materials(bin_material)
    p.enable_rigidbody(False, collision_shape="BOX", friction=100.0,
                       linear_damping=0.99, angular_damping=0.99)

floor = bproc.object.create_primitive("PLANE", scale=[1.5, 1.5, 1], location=[0, 0, -WALL])
floor.enable_rigidbody(False, collision_shape="BOX", friction=100.0)
floor_material = bproc.material.create("floor_material")
floor.replace_materials(floor_material)
cc_textures = bproc.loader.load_ccmaterials(args.cc_textures) if args.cc_textures else []


def pattern_material(i, size=512):
    """Procedural floor texture: marker-like grids, checkerboards, rectangles or blotches.
    Real scenes have busy, high-contrast backgrounds; plain floors make the model fragile."""
    import bpy
    rng = np.random.default_rng(args.seed * 1000 + i)
    kind = i % 4
    c1, c2 = rng.uniform(0, 1, 3), rng.uniform(0, 1, 3)
    if kind == 0:   # random black/white blocks (like calibration marker boards)
        n = int(rng.integers(8, 48))
        grid = rng.integers(0, 2, (n, n)).astype(float)
        img = np.kron(grid, np.ones((size // n + 1, size // n + 1)))[:size, :size]
        rgb = np.stack([img] * 3, -1)
    elif kind == 1:  # checkerboard with random colours
        n = int(rng.integers(4, 24))
        yy, xx = np.mgrid[0:size, 0:size] * n // size
        mask = ((yy + xx) % 2)[..., None]
        rgb = mask * c1 + (1 - mask) * c2
    elif kind == 2:  # random rectangles
        rgb = np.ones((size, size, 3)) * c1
        for _ in range(40):
            x0, y0 = rng.integers(0, size, 2)
            w, h = rng.integers(10, size // 3, 2)
            rgb[y0:y0 + h, x0:x0 + w] = rng.uniform(0, 1, 3)
    else:            # smooth blotches
        small = rng.uniform(0, 1, (8, 8, 1))
        img = np.kron(small, np.ones((size // 8, size // 8, 1)))
        rgb = img * c1 + (1 - img) * c2
    rgba = np.concatenate([rgb, np.ones((size, size, 1))], -1).astype(np.float32)
    image = bpy.data.images.new(f"floor_pattern_{i}", size, size)
    image.pixels.foreach_set(rgba.ravel())
    mat = bproc.material.create(f"floor_pattern_{i}")
    mat.set_principled_shader_value("Base Color", image)
    return mat


floor_patterns = [pattern_material(i) for i in range(12)]

# ---------------------------------------------------------------- lights
light_plane = bproc.object.create_primitive("PLANE", scale=[2, 2, 1], location=[0, 0, 3])
light_material = bproc.material.create("light_material")
light_point = bproc.types.Light()

bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.set_max_amount_of_samples(args.samples)


def drop_pose(obj):
    """Random pose above the bin opening: physics then drops the part in."""
    margin = 0.04
    obj.set_location(np.random.uniform([-BIN_L / 2 + margin, -BIN_W / 2 + margin, 0.08],
                                       [BIN_L / 2 - margin, BIN_W / 2 - margin, 0.45]))
    obj.set_rotation_euler(bproc.sampler.uniformSO3())


def scatter_pose(obj):
    obj.set_location(np.random.uniform([-0.45, -0.35, 0.05], [0.45, 0.35, 0.40]))
    obj.set_rotation_euler(bproc.sampler.uniformSO3())


def inside_bin(obj):
    x, y, z = obj.get_location()
    return abs(x) < BIN_L / 2 and abs(y) < BIN_W / 2 and -0.01 < z < BIN_H + 0.05


os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, "meta.json"), "w") as f:
    json.dump({"dataset": dataset_name, "obj_ids": obj_ids, "views_per_scene": args.views,
               "image_size": [W, H], "K": K.tolist(), "bin_inner_size_m": [BIN_L, BIN_W, BIN_H]}, f, indent=2)

for scene in range(args.num_scenes):
    # 1. pick parts for this scene
    n = int(np.random.randint(args.min_parts, args.max_parts + 1))
    scene_parts = list(np.random.choice(pool, size=min(n, len(pool)), replace=False))

    # 2. domain randomization: materials, bin colour, floor, lights
    for obj in scene_parts:
        mat = obj.get_materials()[0]
        grey = np.random.uniform(0.1, 0.9)
        mat.set_principled_shader_value("Base Color", [grey, grey, grey, 1])
        mat.set_principled_shader_value("Roughness", np.random.uniform(0.05, 0.6))
        mat.set_principled_shader_value("Metallic", np.random.uniform(0.0, 0.6))
        obj.enable_rigidbody(True, mass=0.1, friction=100.0, linear_damping=0.99, angular_damping=0.99)
        obj.hide(False)

    bin_material.set_principled_shader_value(
        "Base Color", list(np.random.uniform([0.05, 0.05, 0.05], [0.9, 0.9, 0.9])) + [1])
    bin_material.set_principled_shader_value("Roughness", np.random.uniform(0.3, 0.9))
    r = np.random.rand()
    if cc_textures and r < 0.4:
        floor.replace_materials(np.random.choice(cc_textures))
    elif r < 0.8:
        floor.replace_materials(np.random.choice(floor_patterns))
    else:
        floor_material.set_principled_shader_value(
            "Base Color", list(np.random.uniform([0.1, 0.1, 0.1], [0.9, 0.9, 0.9])) + [1])
        floor.replace_materials(floor_material)

    k = int(np.random.randint(0, args.distractors + 1)) if distractors else 0
    scene_distractors = list(np.random.choice(distractors, size=min(k, len(distractors)), replace=False))
    for obj in scene_distractors:
        mat = obj.get_materials()[0]
        mat.set_principled_shader_value("Base Color", list(np.random.uniform(0.05, 0.95, 3)) + [1])
        mat.set_principled_shader_value("Roughness", np.random.uniform(0.05, 0.9))
        obj.enable_rigidbody(True, mass=0.1, friction=100.0, linear_damping=0.99, angular_damping=0.99)
        obj.hide(False)

    light_material.make_emissive(emission_strength=np.random.uniform(2, 6),
                                 emission_color=list(np.random.uniform([0.6] * 3, [1.0] * 3)) + [1.0])
    light_plane.replace_materials(light_material)
    light_point.set_energy(np.random.uniform(50, 300))
    light_point.set_color(np.random.uniform([0.6] * 3, [1.0] * 3))
    light_point.set_location(bproc.sampler.shell(center=[0, 0, 0], radius_min=0.8, radius_max=1.5,
                                                 elevation_min=30, elevation_max=89))

    # 3. drop the parts into the bin with physics
    bproc.object.sample_poses(scene_parts, sample_pose_func=drop_pose,
                              objects_to_check_collisions=scene_parts + bin_parts, max_tries=1000)
    if scene_distractors:  # distractors land in the bin or on the table around it
        bproc.object.sample_poses(scene_distractors, sample_pose_func=scatter_pose,
                                  objects_to_check_collisions=scene_parts + scene_distractors + bin_parts,
                                  max_tries=200)
    bproc.object.simulate_physics_and_fix_final_poses(min_simulation_time=2, max_simulation_time=10,
                                                      check_object_interval=1, substeps_per_frame=20,
                                                      solver_iters=25)

    # parts that bounced out of the bin are not labelled
    in_bin = [o for o in scene_parts if inside_bin(o)]
    for o in scene_parts:
        if o not in in_bin:
            o.hide(True)
    if not in_bin:
        print(f"scene {scene}: no parts landed in the bin, skipping")
    else:
        # 4. top-down camera views with small random offsets (like a ceiling-mounted camera)
        for v in range(args.views):
            # camera on a dome above the bin: straight down to tilted by up to (90 - min_elevation) deg
            location = bproc.sampler.shell(center=[0, 0, 0], radius_min=0.60, radius_max=0.90,
                                           elevation_min=args.min_elevation, elevation_max=89.9)
            poi = np.array([np.random.uniform(-0.03, 0.03), np.random.uniform(-0.03, 0.03), 0.0])
            rot = bproc.camera.rotation_from_forward_vec(poi - location,
                                                         inplane_rot=np.random.uniform(-np.pi, np.pi))
            bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(location, rot), frame=v)

        # 5. render + write RGB, depth, masks and 6D poses (BOP format)
        data = bproc.renderer.render()
        bproc.writer.write_bop(os.path.join(args.out, "bop_data"), target_objects=in_bin,
                               dataset=dataset_name, depth_scale=0.1, depths=data["depth"],
                               colors=data["colors"], color_file_format="JPEG", ignore_dist_thres=10)
        print(f"scene {scene + 1}/{args.num_scenes}: {len(in_bin)} parts, {args.views} views")

    # 6. reset for the next scene
    for obj in scene_parts + scene_distractors:
        obj.disable_rigidbody()
        obj.hide(True)
        obj.set_location(FAR_AWAY)
    bproc.utility.reset_keyframes()
