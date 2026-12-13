"""Download ASVspoof 5 archives from Zenodo with parallel HTTP range requests.

Zenodo throttles each connection, so we fetch fixed-size chunks of each tar in parallel and
append them to the tar in order. The tar always holds a contiguous prefix, so it can be
extracted at any time (pehchaan.voice.data.extract_available). Resumable: starts from each
file's current size. Usage:
    python scripts/fetch_asvspoof5.py --dest C:/Users/kasha/pehchaan-data/raw/asvspoof5 \
        --files flac_T_aa.tar flac_D_aa.tar flac_E_aa.tar flac_E_ab.tar --workers 16
"""
from __future__ import annotations

import argparse
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://zenodo.org/records/14498691/files/{f}?download=1"
CHUNK = 8 * 1024 * 1024


_SIZES: dict[str, int] = {}


def total_size(f: str) -> int:
    if not _SIZES:
        import json
        with urllib.request.urlopen("https://zenodo.org/api/records/14498691", timeout=120) as r:
            _SIZES.update({x["key"]: int(x["size"]) for x in json.load(r)["files"]})
    return _SIZES[f]


def get_range(f: str, a: int, b: int, tries: int = 8) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(URL.format(f=f), headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) == b - a + 1:
                return data
        except Exception as e:  # noqa: BLE001
            print(f"retry {f} {a}: {type(e).__name__}", flush=True)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed {f} {a}-{b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-mb", type=float, default=None, help="only fetch the first N MB of each archive (usable prefix)")
    args = ap.parse_args()
    dest = Path(args.dest)
    jobs, state = [], {}
    for f in args.files:
        p = dest / f
        size = total_size(f)
        if args.max_mb:
            size = min(size, int(args.max_mb * 1e6))
        have = p.stat().st_size if p.exists() else 0
        state[f] = {"path": p, "next": have, "pending": {}, "lock": threading.Lock(), "size": size}
        for a in range(have, size, CHUNK):
            jobs.append((f, a, min(size, a + CHUNK) - 1))
        print(f"{f}: have {have / 1e6:.0f} MB of {size / 1e6:.0f} MB", flush=True)
    # interleave files so every archive grows together (train/dev/eval all get data)
    jobs.sort(key=lambda j: (j[1] - state[j[0]]["next"], j[0]))

    def work(job):
        f, a, b = job
        data = get_range(f, a, b)
        st = state[f]
        with st["lock"]:
            st["pending"][a] = data
            with open(st["path"], "ab") as fh:
                while st["next"] in st["pending"]:
                    d = st["pending"].pop(st["next"])
                    fh.write(d)
                    st["next"] += len(d)
        return f

    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for _ in ex.map(work, jobs):
            done += 1
            if done % 8 == 0:
                mb = sum(s["next"] for s in state.values()) / 1e6
                print(f"[{time.time() - t0:.0f}s] " + "  ".join(f"{k}:{v['next'] / 1e6:.0f}MB" for k, v in state.items()) + f"  total {mb:.0f}MB", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
