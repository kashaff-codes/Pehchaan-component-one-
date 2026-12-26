"""File-level test, scored exactly as the API scores an upload (4 s / 2 s windows, highest window wins).

Sets (none used in training or tuning):
  * modern TTS test files (scripts/add_modern_tts.py): unseen voices of trained engines, and held-out engines
  * real speech: ASVspoof 5 eval bonafide files and held-out-speaker LUMS Urdu bonafide files (false alarms)

Every model version given is scored on the same files, so the table is a before/after comparison.
    python scripts/eval_files.py --versions pehchaan-voice-0.2 pehchaan-voice-0.3
Writes results/modern_tts_eval.json and results/tables/modern_tts_files.csv.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from pehchaan.voice import config, data, metrics  # noqa: E402


def file_sets(n_real: int, seed: int) -> pd.DataFrame:
    man = data.load_manifest()
    tt = man[man.cache == "tts_test"].copy()
    held = set(json.loads('["gtts", "kokoro", "xtts"]'))
    tt["group"] = np.where(tt.generator.isin(held), "unseen engine: " + tt.generator, "seen engine, unseen voice/text: " + tt.generator)
    ev = man[(man.cache == "eval") & (man.label == 0) & (man.codec == "-")]
    ev = ev.sample(min(n_real, len(ev)), random_state=seed).assign(group="real: ASVspoof 5 eval (clean)")
    ur = man[(man.cache == "urdu_test") & (man.label == 0)]
    ur = ur.sample(min(n_real, len(ur)), random_state=seed).assign(group="real: Urdu, held-out speakers")
    df = pd.concat([tt, ev, ur], ignore_index=True)
    root = config.load().paths.data_root.replace("\\", "/")
    df["path"] = [str(p).replace("\\", "/").replace("C:/Users/kasha/pehchaan-data", root).replace("/data/", root + "/", 1)
                  if not str(p).startswith(root) else str(p) for p in df.path]
    return df[["group", "generator", "speaker", "label", "path"]]


def score(version: str, paths: list[str]) -> list[float]:
    from pehchaan.voice.infer import VoiceDetector
    det = VoiceDetector(Path(config.path("models")) / version / "deployed.json")
    out = []
    for p in tqdm(paths, desc=version):
        try:
            out.append(det.check(Path(p).read_bytes())["score"])
        except Exception:
            out.append(float("nan"))
    del det; gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", required=True)
    ap.add_argument("--n-real", type=int, default=400)
    a = ap.parse_args()
    cfg = config.load()
    df = file_sets(a.n_real, cfg.seed)
    for v in a.versions:
        df[v] = score(v, df.path.tolist())
    hi, lo = cfg.bands.high, cfg.bands.low
    rows = []
    for g, sub in df.groupby("group", sort=False):
        for v in a.versions:
            s = sub[v].dropna().to_numpy()
            k_hi, k_lo = int((s >= hi).sum()), int((s >= lo).sum())
            ci = metrics.wilson(k_hi, len(s))
            rows.append({"group": g, "version": v, "n": len(s), "flagged": k_hi / max(1, len(s)),
                         "flagged_ci_low": ci[0], "flagged_ci_high": ci[1],
                         "flagged_or_inconclusive": k_lo / max(1, len(s)), "mean_score": float(s.mean()) if len(s) else None})
    t = pd.DataFrame(rows)
    d = Path(config.path("results"))
    (d / "tables").mkdir(exist_ok=True)
    t.to_csv(d / "tables" / "modern_tts_files.csv", index=False)
    df.drop(columns=["path"]).assign(file=[Path(p).name for p in df.path]).to_csv(d / "scores" / "modern_tts_files.csv", index=False)
    (d / "modern_tts_eval.json").write_text(json.dumps({"bands": {"low": lo, "high": hi}, "rows": rows}, indent=2))
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(t.pivot_table(index="group", columns="version", values="flagged", sort=False).round(3))


if __name__ == "__main__":
    main()
