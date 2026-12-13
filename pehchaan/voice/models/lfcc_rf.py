"""Model 1: LFCC (+ deltas, delta-deltas) mean/std -> Random Forest. CPU, interpretable baseline."""
from __future__ import annotations

import numpy as np
from scipy.fft import dct
from sklearn.ensemble import RandomForestClassifier

from .. import config
from ..audio import SR


def _linear_fbank(n_filters: int, n_fft: int, sr: int) -> np.ndarray:
    edges = np.linspace(0, sr / 2, n_filters + 2)
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_filters, len(bins)))
    for i in range(n_filters):
        lo, c, hi = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb


def _delta(x: np.ndarray, N: int = 2) -> np.ndarray:
    pad = np.pad(x, ((N, N), (0, 0)), mode="edge")
    den = 2 * sum(n * n for n in range(1, N + 1))
    return sum(n * (pad[N + n: len(x) + N + n] - pad[N - n: len(x) + N - n]) for n in range(1, N + 1)) / den


def lfcc(x: np.ndarray) -> np.ndarray:
    """(frames, 3 * n_lfcc) LFCC + delta + delta-delta."""
    c = config.load().models.lfcc_rf
    win, hop = int(SR * c.win_ms / 1000), int(SR * c.hop_ms / 1000)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    nf = 1 + max(0, (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(nf)[:, None]
    frames = x[idx] * np.hamming(win)
    spec = np.abs(np.fft.rfft(frames, n=c.n_fft)) ** 2
    fb = _linear_fbank(c.n_filters, c.n_fft, SR)
    e = np.log(spec @ fb.T + 1e-10)
    ceps = dct(e, type=2, axis=1, norm="ortho")[:, : c.n_lfcc]
    d1 = _delta(ceps)
    return np.hstack([ceps, d1, _delta(d1)])


def clip_features(x: np.ndarray) -> np.ndarray:
    f = lfcc(x)
    return np.concatenate([f.mean(axis=0), f.std(axis=0)]).astype(np.float32)  # 120 numbers


def feature_names() -> list[str]:
    n = config.load().models.lfcc_rf.n_lfcc
    base = [f"lfcc{i}" for i in range(n)] + [f"d_lfcc{i}" for i in range(n)] + [f"dd_lfcc{i}" for i in range(n)]
    return [f"mean_{b}" for b in base] + [f"std_{b}" for b in base]


def make_model(seed: int) -> RandomForestClassifier:
    c = config.load().models.lfcc_rf
    return RandomForestClassifier(n_estimators=c.n_estimators, max_depth=c.max_depth, n_jobs=-1,
                                  class_weight="balanced", random_state=seed)
