"""Rebuild only the training cache from every downloaded training clip; dev, eval and Urdu stay fixed.

Writes work/cache/train_v2.npy and results/manifest_train_v2.csv; --swap then makes them the
training set (old train cache kept as train_v1.npy) so before/after numbers use the same tests.
    python scripts/extend_train.py          # extract + preprocess
    python scripts/extend_train.py --swap   # make train_v2 the training set
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pehchaan.voice import config, data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap", action="store_true")
    a = ap.parse_args()
    cfg = config.load()
    cache = Path(cfg.paths.work) / "cache"
    res = Path(config.path("results"))
    if a.swap:
        man = data.load_manifest()
        v2 = pd.read_csv(res / "manifest_train_v2.csv", dtype={"codec": str, "attack_tag": str})
        v2["cache"] = "train"
        (cache / "train.npy").replace(cache / "train_v1.npy")
        (cache / "train_v2.npy").replace(cache / "train.npy")
        if (cache / "train_aug.npy").exists():
            (cache / "train_aug.npy").replace(cache / "train_aug_v1.npy")
        man = pd.concat([man[man.cache != "train"], v2[[c for c in man.columns if c in v2.columns]]], ignore_index=True)
        man.to_csv(data.manifest_path(), index=False)
        print("swapped:", int((man.cache == "train").sum()), "training clips")
        return
    n = len(data.extract_available("train"))
    print("train files extracted:", n)
    j = json.loads((res / "extract.json").read_text()); j["train"] = n
    (res / "extract.json").write_text(json.dumps(j, indent=2))
    df = data.sample_asv("train", np.random.default_rng(cfg.seed))
    print(f"train: {len(df)} clips ({int((df.label == 0).sum())} real)")
    ok = data.preprocess(df, "train_v2")
    ok = ok[[c for c in data.MANIFEST_COLS if c in ok.columns]]
    ok.to_csv(res / "manifest_train_v2.csv", index=False)
    print("cached", len(ok))


if __name__ == "__main__":
    main()
