"""Train the three models on the cached clips and score every split.

Scores go to results/scores/<model>_<cache>.csv (sha256, raw score). Calibration and all tests
happen in evaluate.py, from these files only.
"""
from __future__ import annotations

import json
import random
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from . import audio, config, data, metrics
from .models import lfcc_rf
from .models.aasist import AASIST, XLSRAASIST

NEURAL = ("aasist", "xlsr")


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def model_dir(name: str) -> Path:
    d = Path(config.path("models")) / config.load().model_version / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def score_dir() -> Path:
    d = Path(config.path("results")) / "scores"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_run(row: dict):
    p = Path(config.path("results")) / "experiment_log.csv"
    df = pd.DataFrame([row])
    df.to_csv(p, mode="a", header=not p.exists(), index=False)


def train_arrays(man: pd.DataFrame):
    tr = man[man.cache == "train"].sort_values("cache_index")
    X = data.load_cache("train")
    y = tr.label.to_numpy()
    cache = Path(config.load().paths.work) / "cache"
    arrays, ys = [X], [y]
    aug = config.load().augment.enabled
    if aug and (cache / "train_aug.npy").exists():
        arrays.append(np.load(cache / "train_aug.npy", mmap_mode="r")); ys.append(y)
    # Urdu fine-tune speakers (scripts/urdu_split.py); their speakers never appear in urdu_test
    ur = man[man.cache == "urdu_train"].sort_values("cache_index")
    if config.load().subset.get("urdu_finetune") and len(ur):
        yu = ur.label.to_numpy()
        arrays.append(data.load_cache("urdu_train")); ys.append(yu)
        if aug and (cache / "urdu_train_aug.npy").exists():
            arrays.append(np.load(cache / "urdu_train_aug.npy", mmap_mode="r")); ys.append(yu)
    # modern TTS engines (scripts/make_modern_tts.py + add_modern_tts.py), repeated tts_repeat times
    tt = man[man.cache == "tts_train"].sort_values("cache_index")
    if config.load().subset.get("modern_tts") and len(tt):
        yt = tt.label.to_numpy()
        for _ in range(int(config.load().subset.get("tts_repeat", 1))):
            arrays.append(data.load_cache("tts_train")); ys.append(yt)
            if aug and (cache / "tts_train_aug.npy").exists():
                arrays.append(np.load(cache / "tts_train_aug.npy", mmap_mode="r")); ys.append(yt)
    return arrays, np.concatenate(ys)


def selection_set(man: pd.DataFrame):
    """Checkpoint selection data: dev, plus the modern TTS validation clips (fakes) when present."""
    dev = man[man.cache == "dev"].sort_values("cache_index")
    X, y = [np.asarray(data.load_cache("dev"))], [dev.label.values]
    tv = man[man.cache == "tts_val"].sort_values("cache_index")
    if config.load().subset.get("modern_tts") and len(tv):
        X.append(np.asarray(data.load_cache("tts_val"))); y.append(tv.label.values)
    return np.concatenate(X), np.concatenate(y)


def caches_to_score(man: pd.DataFrame) -> list[str]:
    return [c for c in ["dev", "eval", "urdu_test", "tts_val"] if (man.cache == c).any()]


# --------------------------------------------------------------------------- LFCC + RF
def run_lfcc_rf(man: pd.DataFrame):
    cfg = config.load()
    seed_all(cfg.seed)
    t0 = time.time()
    arrays, y = train_arrays(man)
    feats = np.stack([lfcc_rf.clip_features(audio.from_int16(x)) for A in arrays for x in tqdm(A, desc="lfcc train")])
    rf = lfcc_rf.make_model(cfg.seed).fit(feats, y)
    joblib.dump(rf, model_dir("lfcc_rf") / "model.joblib")
    imp = pd.DataFrame({"feature": lfcc_rf.feature_names(), "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(Path(config.path("results")) / "lfcc_rf_feature_importance.csv", index=False)
    train_time = time.time() - t0
    for c in caches_to_score(man):
        sub = man[man.cache == c].sort_values("cache_index")
        X = data.load_cache(c)
        F = np.stack([lfcc_rf.clip_features(audio.from_int16(x)) for x in tqdm(X, desc=f"lfcc {c}")])
        p = np.clip(rf.predict_proba(F)[:, 1], 1e-4, 1 - 1e-4)
        pd.DataFrame({"sha256": sub.sha256.values, "score": np.log(p / (1 - p))}).to_csv(score_dir() / f"lfcc_rf_{c}.csv", index=False)
    dev = man[man.cache == "dev"].sort_values("cache_index")
    s = pd.read_csv(score_dir() / "lfcc_rf_dev.csv").score.values
    e, thr = metrics.eer(s, dev.label.values)
    f1 = metrics.at_threshold(s, dev.label.values, thr)["f1"]
    log_run({"timestamp": datetime.now().isoformat(timespec="seconds"), "model": "lfcc_rf",
             "settings": json.dumps(dict(cfg.models.lfcc_rf)), "n_train": len(y), "epochs": None,
             "dev_eer": e, "dev_f1": f1, "train_time_s": round(train_time, 1), "frontend": "LFCC"})
    print(f"[lfcc_rf] dev EER {e:.4f}  F1 {f1:.4f}  ({train_time:.0f}s)")


# --------------------------------------------------------------------------- neural
def build(name: str):
    c = config.load().models[name]
    n = audio.window_samples()
    if name == "aasist":
        return AASIST(n)
    return XLSRAASIST(c["hf_name"], c["freeze_frontend"], n, c.get("unfreeze_top", 0))


@torch.no_grad()
def predict(model, X: np.ndarray, device, batch: int = 32) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(audio.from_int16(np.asarray(X[i:i + batch]))).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def run_neural(name: str, man: pd.DataFrame, max_minutes: float | None = None):
    cfg = config.load()
    c = cfg.models[name]
    seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build(name)
    if c.get("init_from"):  # continue from an earlier version's weights (e.g. v0.3 starts from v0.2)
        init = Path(config.path("models")) / c["init_from"]
        model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        print(f"[{name}] initialised from {init}")
    model = model.to(device)
    arrays, y = train_arrays(man)
    idx = [(a, i) for a, A in enumerate(arrays) for i in range(len(A))]
    pos_w = torch.tensor([(y == 0).sum() / max(1, (y == 1).sum())], device=device, dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "xlsr" and (not c["freeze_frontend"] or c.get("unfreeze_top")):
        ssl = set(id(p) for p in model.ssl.parameters())
        groups = [{"params": [p for p in params if id(p) in ssl], "lr": c["lr_frontend"]},
                  {"params": [p for p in params if id(p) not in ssl], "lr": c["lr"]}]
    else:
        groups = [{"params": params, "lr": c["lr"]}]
    opt = torch.optim.Adam(groups, weight_decay=c["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    Xsel, ysel = selection_set(man)
    best, bad, ep, t0 = 1.0, 0, 0, time.time()
    budget = (max_minutes or c.get("max_minutes") or 1e9) * 60
    rng = np.random.default_rng(cfg.seed)
    stopped = "max_epochs"
    for ep in range(1, c["epochs"] + 1):
        model.train()
        order = rng.permutation(len(idx))
        tot, nb = 0.0, 0
        for s in tqdm(range(0, len(order), c["batch_size"]), desc=f"{name} ep{ep}"):
            bi = order[s:s + c["batch_size"]]
            if len(bi) < 2:
                continue
            xb = np.stack([arrays[idx[j][0]][idx[j][1]] for j in bi])
            xb = torch.from_numpy(audio.from_int16(xb)).to(device)
            yb = torch.from_numpy(y[bi].astype(np.float32)).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logit = model(xb)
            loss = lossf(logit.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += float(loss); nb += 1
            if time.time() - t0 > budget:
                break
        e, _ = metrics.eer(predict(model, Xsel, device), ysel)
        print(f"[{name}] epoch {ep} loss {tot / max(1, nb):.4f} selection EER {e:.4f}")
        if e < best:
            best, bad = e, 0
            torch.save(model.state_dict(), model_dir(name) / "model.pt")
        else:
            bad += 1
        if bad >= c["patience"]:
            stopped = "early_stop"; break
        if time.time() - t0 > budget:
            stopped = "time_budget"; break
    train_time = time.time() - t0
    model.load_state_dict(torch.load(model_dir(name) / "model.pt", map_location=device))
    for cc in caches_to_score(man):
        sub = man[man.cache == cc].sort_values("cache_index")
        s = predict(model, data.load_cache(cc), device)
        pd.DataFrame({"sha256": sub.sha256.values, "score": s}).to_csv(score_dir() / f"{name}_{cc}.csv", index=False)
    dev = man[man.cache == "dev"].sort_values("cache_index")
    ydev = dev.label.values
    sdev = pd.read_csv(score_dir() / f"{name}_dev.csv").score.values
    e, thr = metrics.eer(sdev, ydev)
    f1 = metrics.at_threshold(sdev, ydev, thr)["f1"]
    settings = dict(c); settings["stopped"] = stopped
    log_run({"timestamp": datetime.now().isoformat(timespec="seconds"), "model": name, "settings": json.dumps(settings),
             "n_train": len(y), "epochs": ep, "dev_eer": e, "dev_f1": f1, "train_time_s": round(train_time, 1),
             "frontend": "sinc" if name == "aasist" else (f"XLS-R top {c.get('unfreeze_top')} layers fine-tuned" if c.get("unfreeze_top")
                                                       else "XLS-R frozen" if c["freeze_frontend"] else "XLS-R fine-tuned")})
    print(f"[{name}] best dev EER {e:.4f} F1 {f1:.4f} ({train_time:.0f}s, {stopped})")
    del model; torch.cuda.empty_cache()
