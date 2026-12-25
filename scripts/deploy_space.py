"""Assemble the Hugging Face Space build context and (optionally) upload it.

    python scripts/deploy_space.py --stage <dir>                 # copy files only (for a local docker build)
    python scripts/deploy_space.py --stage <dir> --push <user>/<space>   # also create/update the Space

Uploading uses the token saved by `hf auth login` (or HF_TOKEN). Only the deployed model is shipped.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(dst: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from pehchaan.voice import config
    ver = config.load().model_version
    dep = json.loads((ROOT / "models" / ver / "deployed.json").read_text())
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "pehchaan", dst / "pehchaan", ignore=ignore)
    shutil.copytree(ROOT / "configs", dst / "configs", ignore=ignore)
    m = dst / "models" / ver
    m.mkdir(parents=True)
    shutil.copy2(ROOT / "models" / ver / "deployed.json", m / "deployed.json")
    shutil.copytree(ROOT / "models" / ver / dep["model"], m / dep["model"])
    for f in ("Dockerfile", "README.md"):
        shutil.copy2(ROOT / "deploy" / "hf_space" / f, dst / f)
    (dst / ".gitattributes").write_text("*.pt filter=lfs diff=lfs merge=lfs -text\n*.joblib filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e9
    print(f"staged {ver} ({dep['model']}) into {dst}, {size:.2f} GB")


def push(src: Path, repo: str) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    print("signed in as", api.whoami()["name"])
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(src), repo_id=repo, repo_type="space",
                      commit_message="Deploy pehchaan voice check")
    print(f"pushed: https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, type=Path)
    ap.add_argument("--push", metavar="USER/SPACE")
    a = ap.parse_args()
    stage(a.stage)
    if a.push:
        push(a.stage, a.push)
