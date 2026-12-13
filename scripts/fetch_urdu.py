"""Download a speaker-balanced subset of the LUMS Urdu deepfake set (CC BY-NC 4.0, non-commercial).

Repo layout on Hugging Face (CSALT/deepfake_detection_dataset_urdu):
  Bonafide/Speaker_XX/Part 1|Part 2/*.wav, Spoofed_Tacotron/Speaker_XX/*.wav, Spoofed_TTS/Speaker_XX/*.wav (VITS)
Takes the first --per files (sorted) of every speaker in every part. Resumable.
"""
from __future__ import annotations

import argparse
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi

REPO = "CSALT/deepfake_detection_dataset_urdu"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--per", type=int, default=80, help="files per speaker per part")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    api = HfApi()
    dest = Path(a.dest)
    todo = []
    for part in ["Bonafide", "Spoofed_Tacotron", "Spoofed_TTS"]:
        spk = [e.path for e in api.list_repo_tree(REPO, path_in_repo=part, repo_type="dataset")]
        for s in sorted(spk):
            files = sorted(e.path for e in api.list_repo_tree(REPO, path_in_repo=s, repo_type="dataset", recursive=True)
                           if e.path.endswith(".wav"))
            if part == "Bonafide":  # split evenly across Part 1 / Part 2 sessions
                p1 = [f for f in files if "/Part 1/" in f][: a.per // 2]
                p2 = [f for f in files if "/Part 2/" in f][: a.per - len(p1)]
                files = p1 + p2
            todo += files[: a.per]
        print(part, "listed; total so far", len(todo), flush=True)

    def get(p):
        out = dest / p
        if out.exists() and out.stat().st_size > 0:
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        url = BASE + urllib.parse.quote(p)
        for _ in range(5):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    data = r.read()
                tmp = out.with_suffix(".part"); tmp.write_bytes(data); tmp.replace(out)
                return
            except Exception as e:  # noqa: BLE001
                err = e
        print("FAILED", p, err, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(get, todo), 1):
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print("URDU DONE", len(todo), flush=True)


if __name__ == "__main__":
    main()
