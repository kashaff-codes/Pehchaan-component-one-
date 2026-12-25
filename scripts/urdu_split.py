"""Split LUMS Urdu by speaker: a few speakers for fine-tuning (urdu_train), the rest held out (urdu_test).

No speaker is in both, so the Urdu test measures new voices. Run once, after the manifest exists.
The speakers are drawn with the project seed and recorded in results/urdu_split.csv.
    python scripts/urdu_split.py --n-train-speakers 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pehchaan.voice import config, data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-speakers", type=int, default=6)
    a = ap.parse_args()
    cfg = config.load()
    man = data.load_manifest()
    if (man.cache == "urdu_train").any():
        print("already split"); return
    cache = Path(cfg.paths.work) / "cache"
    ur = man[man.cache == "urdu_test"].sort_values("cache_index")
    X = np.load(cache / "urdu_test.npy")
    spk = sorted(ur.speaker.unique())
    train_spk = sorted(np.random.default_rng(cfg.seed).choice(spk, a.n_train_speakers, replace=False).tolist())
    is_tr = ur.speaker.isin(train_spk).to_numpy()
    np.save(cache / "urdu_test_all.npy", X)                      # keep the original
    np.save(cache / "urdu_train.npy", X[ur.cache_index.to_numpy()[is_tr]])
    np.save(cache / "urdu_test.npy", X[ur.cache_index.to_numpy()[~is_tr]])
    tr, te = ur[is_tr].copy(), ur[~is_tr].copy()
    tr["cache"], tr["split"], tr["cache_index"] = "urdu_train", "urdu_train", np.arange(len(tr))
    te["cache_index"] = np.arange(len(te))
    man = pd.concat([man[man.cache != "urdu_test"], tr, te], ignore_index=True)
    man.to_csv(data.manifest_path(), index=False)
    pd.concat([tr, te])[["sha256", "file", "speaker", "generator", "label", "split"]].to_csv(
        Path(config.path("results")) / "urdu_split.csv", index=False)
    print(f"fine-tune speakers {train_spk}: {len(tr)} clips; held out {len(spk) - len(train_spk)} speakers: {len(te)} clips")


if __name__ == "__main__":
    main()
