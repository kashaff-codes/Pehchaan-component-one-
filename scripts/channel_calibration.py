"""Per-channel calibration for phone (narrowband) audio.

dev has no codec conditions, so we make a phone version of dev (8 kHz band limit, then AMR-NB or
low-rate Opus at random), score it with the deployed model, and fit a second Platt calibration on
it. At inference a bandwidth detector (energy above 4 kHz) picks which calibration to use, so the
eval test routes clips by their audio, never by their codec label. Writes
results/channel_calibration.json and adds the second calibration to deployed.json.
    python scripts/channel_calibration.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from pehchaan.voice import audio, config, data, metrics  # noqa: E402


def _phone(args):
    from pehchaan.voice.augment import codec_roundtrip, narrowband
    clip, seed = args
    rng = np.random.default_rng(seed)
    x = narrowband(audio.from_int16(clip))
    k = rng.integers(3)
    if k == 0:
        x = codec_roundtrip(x, "amr", rng)
    elif k == 1:
        x = narrowband(codec_roundtrip(x, "opus", rng))
    return audio.to_int16(audio.fix_length(np.clip(x, -1, 1), len(clip)))


def ratios(X) -> np.ndarray:
    return np.array([audio.highband_ratio(audio.from_int16(x)) for x in X])


def main():
    cfg = config.load()
    cache = Path(cfg.paths.work) / "cache"
    res = Path(config.path("results"))
    mdir = Path(config.path("models")) / cfg.model_version
    dep = json.loads((mdir / "deployed.json").read_text())
    name = dep["model"]
    man = data.load_manifest()
    dev = man[man.cache == "dev"].sort_values("cache_index")
    Xdev = data.load_cache("dev")
    if not (cache / "dev_phone.npy").exists():
        with ProcessPoolExecutor(4) as ex:
            out = list(tqdm(ex.map(_phone, [(Xdev[i], cfg.seed * 7 + i) for i in range(len(Xdev))], chunksize=16), total=len(Xdev), desc="dev_phone"))
        np.save(cache / "dev_phone.npy", np.stack(out))
    Xph = np.load(cache / "dev_phone.npy", mmap_mode="r")

    import torch
    from pehchaan.voice import train
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train.build(name)
    model.load_state_dict(torch.load(mdir / name / "model.pt", map_location="cpu"))
    model.to(device).eval()
    s_ph = train.predict(model, Xph, device)
    ydev = dev.label.values
    cal_w = metrics.Calibrator(dep["calibration"]["a"], dep["calibration"]["b"])
    cal_n = metrics.Calibrator.fit(s_ph, ydev)
    _, thr_n_raw = metrics.eer(s_ph, ydev)
    thr_n = float(cal_n.prob(thr_n_raw))
    thr_w = float(dep["threshold_prob"])

    # bandwidth detector threshold: midpoint (log scale) between wideband dev and phone dev
    r_w, r_n = ratios(Xdev), ratios(Xph)
    cut = float(np.sqrt(np.percentile(r_n, 99) * max(np.percentile(r_w, 1), 1e-12)))
    det_acc = float(((r_w >= cut).mean() + (r_n < cut).mean()) / 2)

    ev = man[man.cache == "eval"].sort_values("cache_index")
    s_ev = pd.read_csv(res / "scores" / f"{name}_eval.csv").set_index("sha256").loc[ev.sha256].score.values
    nb = ratios(data.load_cache("eval")) < cut
    p_global = cal_w.prob(s_ev)
    p_routed = np.where(nb, cal_n.prob(s_ev), p_global)
    t_routed = np.where(nb, thr_n, thr_w)
    y = ev.label.values

    def rates(flag, m):
        r, f = (y == 0) & m, (y == 1) & m
        return {"n": int(m.sum()), "fpr": float(flag[r].mean()) if r.any() else None, "fnr": float((~flag[f]).mean()) if f.any() else None}

    rows = []
    for c in ["all"] + sorted(ev.codec.unique()):
        m = np.ones(len(ev), bool) if c == "all" else (ev.codec.values == c)
        g, r = rates(p_global >= thr_w, m), rates(p_routed >= t_routed, m)
        rows.append({"codec": c, "n": g["n"], "share_routed_narrowband": float(nb[m].mean()),
                     "fpr_global": g["fpr"], "fnr_global": g["fnr"], "fpr_per_channel": r["fpr"], "fnr_per_channel": r["fnr"]})
    pd.DataFrame(rows).to_csv(res / "tables" / "channel_calibration.csv", index=False)
    out = {"model": name, "calibration_narrowband": cal_n.to_dict() | {"method": "platt_balanced_on_dev_phone"},
           "threshold_prob_narrowband": thr_n, "nb_highband_ratio_cut": cut, "detector_balanced_acc_on_dev": det_acc,
           "dev_phone_eer": metrics.eer(s_ph, ydev)[0], "rows": rows}
    (res / "channel_calibration.json").write_text(json.dumps(out, indent=2))
    dep.update({"calibration_narrowband": out["calibration_narrowband"], "threshold_prob_narrowband": thr_n, "nb_highband_ratio_cut": cut})
    (mdir / "deployed.json").write_text(json.dumps(dep, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
