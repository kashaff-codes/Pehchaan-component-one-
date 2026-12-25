"""Record the key numbers of one model after an improvement step -> results/ablation.csv.

    python scripts/ablation.py --step "baseline (v0.1)" --model xlsr
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from pehchaan.voice import config, data  # noqa: E402
from pehchaan.voice.evaluate import evaluate_model  # noqa: E402


def row(step: str, model: str) -> dict:
    R = evaluate_model(model, data.load_manifest())
    g = lambda *k: (lambda d: d.get("eer") if d else None)(R.get(k[0], {}) if len(k) == 1 else R.get(k[0], {}).get(k[1]))  # noqa: E731
    return {"step": step, "model": model, "dev_eer": g("dev"), "eval_eer": g("eval_all"), "eval_auc": R.get("eval_all", {}).get("auc"),
            "clean_eer": g("clean_english"), "phone_8k_eer": g("phone_call"), "whatsapp_c01_eer": g("whatsapp_c01"),
            "encodec_c04_eer": g("per_codec", "C04"), "mp3_encodec_c07_eer": g("per_codec", "C07"),
            "adversarial_eer": g("adversarial"), "urdu_eer": g("urdu_all"), "urdu_auc": R.get("urdu_all", {}).get("auc")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    ap.add_argument("--model", default="xlsr")
    a = ap.parse_args()
    r = row(a.step, a.model)
    p = Path(config.path("results")) / "ablation.csv"
    pd.DataFrame([r]).to_csv(p, mode="a", header=not p.exists(), index=False)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
