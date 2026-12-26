"""All tests from the plan, computed only from results/scores/*.csv + the manifest.

Calibration and thresholds are fitted on dev only; eval and Urdu sets are scored once.
Outputs: results/results.json, results/tables/*.csv, results/figures/*.png, deployed.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve

from . import config, data, metrics

MODELS = ["lfcc_rf", "aasist", "xlsr", "fusion"]  # fusion: scripts/fuse.py (analysis only, never deployed)
NICE = {"lfcc_rf": "LFCC + Random Forest", "aasist": "AASIST", "xlsr": "XLS-R + AASIST", "fusion": "Fusion (all three)"}
SINGLE = ["lfcc_rf", "aasist", "xlsr"]


def rdir(*p) -> Path:
    d = Path(config.path("results")).joinpath(*p)
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_scores(model: str, man: pd.DataFrame) -> pd.DataFrame | None:
    parts = []
    for c in ["dev", "eval", "urdu_test", "tts_val"]:
        p = Path(config.path("results")) / "scores" / f"{model}_{c}.csv"
        if p.exists():
            s = pd.read_csv(p)
            parts.append(man[man.cache == c].merge(s, on="sha256", how="inner"))
    return pd.concat(parts, ignore_index=True) if parts else None


def block(df: pd.DataFrame, cal, thr) -> dict:
    if df.empty:
        return {"n": 0}
    return metrics.full_report(df.score.values, df.label.values, cal, thr)


def evaluate_model(model: str, man: pd.DataFrame) -> dict | None:
    cfg = config.load()
    S = load_scores(model, man)
    if S is None or not (S.cache == "dev").any():
        return None
    dev, ev, ur = S[S.cache == "dev"], S[S.cache == "eval"], S[S.cache == "urdu_test"]
    tv = S[S.cache == "tts_val"]
    # calibration set: dev, plus the modern TTS validation fakes when this model was trained with them (v0.3)
    cs = pd.concat([dev, tv]) if len(tv) else dev
    cal = metrics.Calibrator.fit(cs.score.values, cs.label.values)
    _, thr_raw = metrics.eer(cs.score.values, cs.label.values)
    thr = float(cal.prob(thr_raw))  # chosen threshold (EER point on the calibration set), probability space
    cd = cal.to_dict()
    if len(tv):
        cd["method"] = "platt_balanced_on_dev_plus_tts_val"
    R = {"model": model, "calibration": cd, "threshold_prob": thr, "dev": block(dev, cal, thr)}
    if len(tv):
        R["tts_val"] = block(pd.concat([dev[dev.label == 0], tv]), cal, thr)
    ev_b = ev[ev.label == 0]
    if len(ev):
        R["eval_all"] = block(ev, cal, thr)
        R["clean_english"] = block(ev[ev.codec == "-"], cal, thr)
        # per attack: that attack's spoofs vs all eval bonafide (same as ASVspoof per-attack EER)
        R["per_attack"] = {a: block(pd.concat([ev_b, g]), cal, thr) for a, g in ev[ev.label == 1].groupby("attack")}
        adv = cfg.evaluation.adversarial_attacks
        R["adversarial"] = block(pd.concat([ev_b, ev[(ev.label == 1) & ev.attack.isin(adv)]]), cal, thr)
        R["non_adversarial"] = block(pd.concat([ev_b, ev[(ev.label == 1) & ~ev.attack.isin(adv)]]), cal, thr)
        R["per_codec"] = {c: block(g, cal, thr) for c, g in ev.groupby("codec")}
        R["phone_call"] = block(ev[ev.codec.isin(cfg.evaluation.phone_codecs)], cal, thr)
        R["whatsapp_c01"] = block(ev[ev.codec.isin(cfg.evaluation.whatsapp_codecs)], cal, thr)
        R["per_attack_tag"] = {t: block(pd.concat([ev_b, g]), cal, thr) for t, g in ev[ev.label == 1].groupby("attack_tag")}
        R["reliability_eval"] = metrics.reliability(cal.prob(ev.score.values), ev.label.values)
    if len(ur):
        R["urdu_all"] = block(ur, cal, thr)
        ur_b = ur[ur.label == 0]
        R["urdu_per_generator"] = {g: block(pd.concat([ur_b, grp]), cal, thr) for g, grp in ur[ur.label == 1].groupby("generator")}
    # subgroup false-positive rate on REAL speech, with Wilson CIs
    sub = {}
    real = pd.concat([ev[ev.label == 0], ur[ur.label == 0]])
    pred = cal.prob(real.score.values) >= thr
    for col in ["gender", "language"]:
        for v, g in real.assign(flag=pred).groupby(col):
            k, n = int(g.flag.sum()), len(g)
            lo, hi = metrics.wilson(k, n, cfg.evaluation.ci_level)
            sub[f"{col}={v}"] = {"n_real": n, "false_alarms": k, "fpr": k / n if n else float("nan"), "ci_lo": lo, "ci_hi": hi}
    R["subgroup_fpr"] = sub
    R["_frames"] = {"eval": ev, "urdu": ur, "cal": cal}
    return R


def shortcut_check(man: pd.DataFrame) -> dict:
    """Can label be predicted from duration / silence / loudness alone? (train -> eval EER)."""
    out = {}
    tr, ev = man[man.cache == "train"], man[man.cache == "eval"]
    if tr.empty or ev.empty:
        return out
    sets = {"raw_duration_silence_loudness": ["raw_duration_s", "lead_sil_s", "trail_sil_s", "raw_rms_db"],
            "silence_only": ["lead_sil_s", "trail_sil_s"],
            "after_trim_duration": ["trimmed_duration_s"]}
    for name, cols in sets.items():
        clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1, class_weight="balanced")
        clf.fit(tr[cols].values, tr.label.values)
        e, _ = metrics.eer(clf.predict_proba(ev[cols].values)[:, 1], ev.label.values)
        out[name] = {"features": cols, "eval_eer": e}
    out["note"] = ("EER near 0.5 = no shortcut. A low EER on raw features means the raw data carries a shortcut; "
                   "the pipeline trims silence, normalises loudness and fixes the window, and the model only sees that.")
    return out


def latency(models_present: list[str], reps: int = 20) -> dict:
    import torch
    from . import audio, train
    from .models import lfcc_rf
    out = {}
    x = np.random.default_rng(0).standard_normal(audio.window_samples()).astype(np.float32) * 0.1
    for m in models_present:
        out[m] = {}
        if m == "lfcc_rf":
            import joblib
            rf = joblib.load(train.model_dir("lfcc_rf") / "model.joblib")
            rf.n_jobs = 1
            t = time.perf_counter()
            for _ in range(reps):
                rf.predict_proba(lfcc_rf.clip_features(x)[None])
            out[m]["cpu_ms"] = (time.perf_counter() - t) / reps * 1000
            continue
        p = train.model_dir(m) / "model.pt"
        if not p.exists():
            continue
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for d in devs:
            model = train.build(m)
            model.load_state_dict(torch.load(p, map_location="cpu")); model.to(d).eval()
            xb = torch.from_numpy(x[None]).to(d)
            n = reps if d == "cuda" else max(3, reps // 4)
            with torch.no_grad():
                model(xb)
                if d == "cuda": torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(n):
                    model(xb)
                if d == "cuda": torch.cuda.synchronize()
            out[m][f"{d}_ms"] = (time.perf_counter() - t) / n * 1000
            del model
    return out


# --------------------------------------------------------------------------- figures
def _det_axis(v):
    return norm.ppf(np.clip(v, 1e-4, 1 - 1e-4))


def figures(all_r: dict):
    fd = rdir("figures")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for m, R in all_r.items():
        ev = R["_frames"]["eval"]
        if ev.empty:
            continue
        fpr, tpr, _ = roc_curve(ev.label, ev.score)
        a1.plot(fpr, tpr, label=f"{NICE[m]} (AUC {R['eval_all']['auc']:.3f})")
        a2.plot(_det_axis(fpr), _det_axis(1 - tpr), label=f"{NICE[m]} (EER {R['eval_all']['eer']:.3f})")
    a1.plot([0, 1], [0, 1], "k:", lw=0.8); a1.set_xlabel("False positive rate (real called fake)"); a1.set_ylabel("True positive rate")
    a1.set_title("ROC, ASVspoof 5 eval subset"); a1.legend(fontsize=8)
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    lims = _det_axis(np.array([0.0005, 0.7]))
    for setl, sett, setlab in ((a2.set_xlim, a2.set_xticks, a2.set_xticklabels), (a2.set_ylim, a2.set_yticks, a2.set_yticklabels)):
        setl(*lims); sett(_det_axis(np.array(ticks))); setlab([f"{t:.1%}" if t < 0.01 else f"{t:.0%}" for t in ticks])
    a2.grid(alpha=0.3)
    a2.set_xlabel("False positive rate"); a2.set_ylabel("False negative rate"); a2.set_title("DET"); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "roc_det_eval.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    for m, R in all_r.items():
        rel = R.get("reliability_eval") or []
        if rel:
            ax.plot([r["mean_prob"] for r in rel], [r["frac_fake"] for r in rel], "o-", label=NICE[m])
    ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_xlabel("Predicted probability synthetic"); ax.set_ylabel("Observed fraction synthetic")
    ax.set_title("Reliability (eval, calibrated on dev)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fd / "reliability_eval.png", dpi=150); plt.close(fig)

    attacks = sorted({a for R in all_r.values() for a in R.get("per_attack", {})})
    if attacks:
        adv = set(config.load().evaluation.adversarial_attacks)
        fig, ax = plt.subplots(figsize=(12, 4.5))
        w = 0.8 / max(1, len(all_r))
        for k, (m, R) in enumerate(all_r.items()):
            ax.bar(np.arange(len(attacks)) + k * w, [R["per_attack"].get(a, {}).get("eer", np.nan) for a in attacks], w, label=NICE[m])
        ax.set_xticks(np.arange(len(attacks)) + w * (len(all_r) - 1) / 2)
        ax.set_xticklabels([a + ("*" if a in adv else "") for a in attacks])
        ax.set_ylabel("EER"); ax.set_title("Per-attack EER on unseen eval attacks (* = adversarial)"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(fd / "per_attack_eer.png", dpi=150); plt.close(fig)

    imp_p = Path(config.path("results")) / "lfcc_rf_feature_importance.csv"
    if imp_p.exists():
        imp = pd.read_csv(imp_p).head(20)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(imp.feature[::-1], imp.importance[::-1]); ax.set_title("LFCC + RF: top 20 feature importances")
        fig.tight_layout(); fig.savefig(fd / "lfcc_rf_importance.png", dpi=150); plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def tables(all_r: dict):
    td = rdir("tables")
    rows = []
    for m, R in all_r.items():
        for test in ["dev", "eval_all", "clean_english", "adversarial", "non_adversarial", "phone_call", "whatsapp_c01", "urdu_all"]:
            if test in R and R[test].get("n"):
                rows.append({"model": m, "test": test, **{k: R[test].get(k) for k in
                             ["n", "n_real", "n_fake", "eer", "auc", "cllr", "accuracy", "precision", "recall", "f1", "fpr", "fnr"]}})
    pd.DataFrame(rows).to_csv(td / "main_metrics.csv", index=False)
    for key, fname in [("per_attack", "per_attack.csv"), ("per_codec", "per_codec.csv"), ("per_attack_tag", "per_attack_tag.csv"),
                       ("urdu_per_generator", "urdu_per_generator.csv"), ("subgroup_fpr", "subgroup_fpr.csv")]:
        rr = [{"model": m, "group": g, **v} for m, R in all_r.items() for g, v in R.get(key, {}).items()]
        if rr:
            pd.DataFrame(rr).to_csv(td / fname, index=False)


def run(with_latency: bool = True) -> dict:
    cfg = config.load()
    man = data.load_manifest()
    all_r = {}
    for m in MODELS:
        R = evaluate_model(m, man)
        if R:
            all_r[m] = R
    out = {"model_version": cfg.model_version, "models": {m: _clean(R) for m, R in all_r.items()},
           "shortcut_check": _clean(shortcut_check(man)),
           "counts": man.groupby(["cache", "label"]).size().rename("n").reset_index().to_dict("records")}
    if with_latency:
        out["latency_ms_per_4s_segment"] = _clean(latency([m for m in all_r if m in SINGLE]))
    # deployed model = lowest dev EER (selection on dev only)
    if all_r:
        best = min([m for m in all_r if m in SINGLE], key=lambda m: all_r[m]["dev"]["eer"])
        dep = {"model": best, "model_version": cfg.model_version, "calibration": all_r[best]["calibration"],
               "threshold_prob": all_r[best]["threshold_prob"], "bands": dict(cfg.bands),
               "selected_by": "lowest dev EER"}
        out["deployed"] = dep
        p = Path(config.path("models")) / cfg.model_version
        p.mkdir(parents=True, exist_ok=True)
        (p / "deployed.json").write_text(json.dumps(dep, indent=2))
    figures(all_r)
    tables(all_r)
    (Path(config.path("results")) / "results.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
