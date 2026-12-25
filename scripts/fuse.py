"""Score fusion: logistic regression on the dev scores of the component models -> results/scores/fusion_*.csv.

Weights are learned on dev only (attacks A09-A16) and applied unchanged to eval and Urdu, so the
fused model is tested on unseen attacks like the others.
    python scripts/fuse.py --models lfcc_rf aasist xlsr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from pehchaan.voice import config, data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["lfcc_rf", "aasist", "xlsr"])
    a = ap.parse_args()
    sd = Path(config.path("results")) / "scores"
    man = data.load_manifest()

    def table(c):
        t = None
        for m in a.models:
            s = pd.read_csv(sd / f"{m}_{c}.csv").rename(columns={"score": m})
            t = s if t is None else t.merge(s, on="sha256")
        return t

    dev = table("dev").merge(man[man.cache == "dev"][["sha256", "label"]], on="sha256")
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(dev[a.models].values, dev.label.values)
    for c in ["dev", "eval", "urdu_test"]:
        if not (sd / f"{a.models[0]}_{c}.csv").exists():
            continue
        t = table(c)
        pd.DataFrame({"sha256": t.sha256, "score": lr.decision_function(t[a.models].values)}).to_csv(sd / f"fusion_{c}.csv", index=False)
    w = {"models": a.models, "weights": dict(zip(a.models, lr.coef_[0].round(4).tolist())), "bias": round(float(lr.intercept_[0]), 4)}
    (Path(config.path("results")) / "fusion.json").write_text(json.dumps(w, indent=2))
    print(w)


if __name__ == "__main__":
    main()
