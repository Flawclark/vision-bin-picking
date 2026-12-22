"""Download only a few chunks of BOP tless_train_pbr.zip (23 GB in full) using HTTP range requests.

Each chunk is one folder of 1,000 PBR images (about 1/50 of the zip). The script reads the zip's
table of contents over the network and fetches only the files of the chunks you ask for.
Hugging Face drops long connections now and then, so the script reconnects and carries on;
files already on disk are skipped, so it is also safe to simply run it again.

    pip install remotezip
    python setup/download_pbr_chunks.py --chunks 0 1 2 3 4 --out data/bop/tless
"""
import argparse
import os
import socket
import time
from pathlib import Path

from remotezip import RemoteZip, RemoteIOError

URL = "https://huggingface.co/datasets/bop-benchmark/tless/resolve/main/tless_train_pbr.zip"


def have(path, size):
    return os.path.exists(path) and os.path.getsize(path) == size


def open_zip():
    try:
        return RemoteZip(URL, timeout=60)
    except TypeError:  # older remotezip without timeout option: socket default below still applies
        return RemoteZip(URL)


def main():
    socket.setdefaulttimeout(60)  # safety net: no network read may hang longer than 60 s
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="data/bop/tless")
    ap.add_argument("--skip", nargs="*", default=["/depth/", "/mask/"],
                    help="parts of each chunk not needed for YOLO (saves about half the download)")
    ap.add_argument("--max_reconnects", type=int, default=200)
    a = ap.parse_args()
    want = tuple(f"train_pbr/{c:06d}/" for c in a.chunks)

    for attempt in range(a.max_reconnects + 1):
        try:
            # timeout: a stalled read raises after 60 s and the loop reconnects, instead of hanging forever
            with open_zip() as z:
                names = [n for n in z.namelist()
                         if any(w in n for w in want) and not n.endswith("/") and not any(s in n for s in a.skip)]
                if not names:
                    raise SystemExit("no matching files; first entries are:\n" + "\n".join(z.namelist()[:10]))
                out = a.out
                if names[0].startswith("tless/"):  # archive has its own top folder: extract one level up
                    out = str(Path(a.out).parent)
                todo = [n for n in names if not have(os.path.join(out, n), z.getinfo(n).file_size)]
                if attempt == 0:
                    gb = sum(z.getinfo(n).compress_size for n in todo) / 1e9
                    print(f"{len(names)} files in chunks {a.chunks}; {len(todo)} still to download ({gb:.2f} GB)")
                t0, done_b = time.time(), 0
                for i, n in enumerate(todo, 1):
                    z.extract(n, out)
                    done_b += z.getinfo(n).compress_size
                    if i % 25 == 0 or i == len(todo):
                        dt = max(time.time() - t0, 1e-6)
                        print(f"  {i}/{len(todo)} files ({n.split('/')[-3]}/{n.split('/')[-2]}), "
                              f"{done_b / 1e6:.0f} MB in {dt:.0f} s, {done_b / 1e6 / dt:.1f} MB/s", flush=True)
            print(f"done: {out}/train_pbr")
            return
        except (RemoteIOError, OSError) as e:  # includes timeouts
            print(f"connection lost ({str(e)[:80]}), reconnecting in 5 s ... [{attempt + 1}/{a.max_reconnects}]")
            time.sleep(5)
    raise SystemExit("too many connection drops; run the same command again later to continue")


if __name__ == "__main__":
    main()
