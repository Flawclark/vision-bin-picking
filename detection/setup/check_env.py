"""Step 0: check that your laptop is ready for Phase 1.

Run:  python setup/check_env.py
"""
import importlib
import shutil
import sys


def ok(msg):
    print(f"  [OK]   {msg}")


def warn(msg):
    print(f"  [WARN] {msg}")


def fail(msg):
    print(f"  [FAIL] {msg}")


print(f"Python {sys.version.split()[0]}")
if sys.version_info < (3, 10):
    warn("Python 3.10-3.12 is recommended.")

# 1. PyTorch + CUDA
try:
    import torch

    ok(f"torch {torch.__version__}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1024**3
        ok(f"CUDA GPU: {props.name}, {vram:.1f} GB VRAM")
        if vram >= 16:
            ok("16 GB+ VRAM: Isaac Sim 6.x is an option for the Phase 6 stretch goal.")
        else:
            warn("Under 16 GB VRAM: stay on the lightweight track (BlenderProc + PyBullet). "
                 "Isaac Sim 6.x lists 16 GB as its minimum.")
    else:
        fail("torch cannot see a CUDA GPU. Reinstall torch with CUDA from https://pytorch.org/get-started/locally/")
except ImportError:
    fail("torch is not installed. Install it with CUDA first (see README).")

# 2. Python packages
for name in ["ultralytics", "blenderproc", "cv2", "numpy", "yaml", "tqdm", "trimesh"]:
    try:
        mod = importlib.import_module(name)
        ok(f"{name} {getattr(mod, '__version__', '')}")
    except ImportError:
        fail(f"{name} missing -> pip install -r requirements.txt")

# 3. blenderproc CLI
if shutil.which("blenderproc"):
    ok("blenderproc command found (first run downloads Blender, ~300 MB)")
else:
    fail("blenderproc command not on PATH. Is your conda env activated?")

print("\nDone. Fix any [FAIL] lines before continuing.")
