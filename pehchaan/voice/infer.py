"""Deployed voice detector: bytes -> shared preprocessing -> per-segment scores -> contract JSON.

Loads models/<model_version>/deployed.json (written by evaluate.py: model picked on dev EER,
Platt calibration fitted on dev). Audio is processed in memory and never stored or logged.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..common import contract
from . import audio, config
from .metrics import Calibrator


class VoiceDetector:
    def __init__(self, deployed_path: str | Path | None = None):
        cfg = config.load()
        p = Path(deployed_path or Path(config.path("models")) / cfg.model_version / "deployed.json")
        if not p.exists():
            raise FileNotFoundError(f"{p} not found: run the pipeline (scripts/run_all.py) first")
        self.meta = json.loads(p.read_text())
        self.name = self.meta["model"]
        self.version = self.meta["model_version"]
        c = self.meta["calibration"]
        self.cal = Calibrator(c["a"], c["b"])
        # per-channel calibration (scripts/channel_calibration.py): phone-band audio gets its own
        n = self.meta.get("calibration_narrowband")
        self.cal_nb = Calibrator(n["a"], n["b"]) if n else None
        self.nb_cut = self.meta.get("nb_highband_ratio_cut")
        b = self.meta.get("bands") or dict(cfg.bands)
        self.bands = contract.Bands(low=b["low"], high=b["high"])
        mdir = p.parent / self.name
        if self.name == "lfcc_rf":
            import joblib
            self.rf = joblib.load(mdir / "model.joblib")
        else:
            import torch
            from .train import build
            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = build(self.name)
            self.model.load_state_dict(torch.load(mdir / "model.pt", map_location="cpu", weights_only=True, mmap=True))
            self.model.to(self.device).eval()

    def _raw_scores(self, windows: list[np.ndarray]) -> np.ndarray:
        if self.name == "lfcc_rf":
            from .models.lfcc_rf import clip_features
            p = np.clip(self.rf.predict_proba(np.stack([clip_features(w) for w in windows]))[:, 1], 1e-4, 1 - 1e-4)
            return np.log(p / (1 - p))
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), 16):
                xb = torch.from_numpy(np.stack(windows[i:i + 16])).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                    out.append(self.model(xb).float().cpu().numpy())
        return np.concatenate(out)

    def check(self, data: bytes) -> dict:
        x = audio.decode(data)
        duration = len(x) / audio.SR
        cfg = config.load()
        if duration > cfg.api.max_duration_s:
            raise audio.AudioDecodeError(f"audio longer than {cfg.api.max_duration_s} s")
        c = audio.clean(x)
        if len(c) / audio.SR < cfg.audio.min_duration_s:
            raise audio.AudioDecodeError("too little speech after trimming silence")
        wins = audio.inference_windows(c)
        cal = self.cal
        if self.cal_nb is not None and audio.highband_ratio(c) < self.nb_cut:
            cal = self.cal_nb  # phone-band (8 kHz) audio
        probs = cal.prob(self._raw_scores([w.audio for w in wins]))
        segs = [contract.Segment(w.start_s, w.end_s, float(p)) for w, p in zip(wins, probs)]
        score = float(max(probs))  # recording score = highest segment score
        r = contract.make_result(modality="audio", score=score, bands=self.bands, sha256=contract.sha256_bytes(data),
                                 model_version=self.version, duration_s=round(duration, 2), segments=segs)
        return r.to_dict()


@lru_cache(maxsize=1)
def get_detector() -> VoiceDetector:
    return VoiceDetector()
