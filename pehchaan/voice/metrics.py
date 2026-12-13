"""Metrics. Convention: label 1 = synthetic (spoof), 0 = real (bonafide); higher score = more synthetic."""
from __future__ import annotations

import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve


def eer(scores, labels) -> tuple[float, float]:
    """Equal error rate and the threshold where FPR == FNR."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def at_threshold(scores, labels, thr: float) -> dict:
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp + fp and tp + fn and prec + rec) else float("nan")
    return {"n": len(y), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
            "accuracy": (tp + tn) / len(y) if len(y) else float("nan"), "precision": prec, "recall": rec, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),   # real voice called fake
            "fnr": fn / (fn + tp) if fn + tp else float("nan"),   # fake voice let through
            "fp": fp, "fn": fn, "tp": tp, "tn": tn}


def auc(scores, labels) -> float:
    y = np.asarray(labels, int)
    return float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else float("nan")


def cllr(llr, labels) -> float:
    """Log-likelihood-ratio cost (bits). llr > 0 supports 'synthetic'. 0 = perfect, 1 = uninformative."""
    llr, y = np.asarray(llr, float), np.asarray(labels, int)
    if len(np.unique(y)) < 2:
        return float("nan")
    c_s = np.mean(np.logaddexp(0, -llr[y == 1])) / math.log(2)
    c_b = np.mean(np.logaddexp(0, llr[y == 0])) / math.log(2)
    return float(0.5 * (c_s + c_b))


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    from scipy.stats import norm
    z = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class Calibrator:
    """Platt scaling fitted on dev with balanced class weights, so a*s+b is an LLR (equal priors)
    and sigmoid(a*s+b) is the probability of 'synthetic' at a 50/50 prior."""

    def __init__(self, a: float = 1.0, b: float = 0.0):
        self.a, self.b = a, b

    @classmethod
    def fit(cls, scores, labels):
        lr = LogisticRegression(class_weight="balanced", C=1e6, max_iter=1000)
        lr.fit(np.asarray(scores, float).reshape(-1, 1), np.asarray(labels, int))
        return cls(float(lr.coef_[0, 0]), float(lr.intercept_[0]))

    def llr(self, s):
        return self.a * np.asarray(s, float) + self.b

    def prob(self, s):
        return 1 / (1 + np.exp(-self.llr(s)))

    def to_dict(self):
        return {"a": self.a, "b": self.b, "method": "platt_balanced_on_dev"}


def reliability(prob, labels, n_bins: int = 10):
    p, y = np.asarray(prob, float), np.asarray(labels, int)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < n_bins - 1 else (p <= 1))
        if m.sum():
            rows.append({"bin_lo": edges[i], "bin_hi": edges[i + 1], "n": int(m.sum()),
                         "mean_prob": float(p[m].mean()), "frac_fake": float(y[m].mean())})
    return rows


def full_report(raw_scores, labels, cal: Calibrator, thr_prob: float) -> dict:
    prob = cal.prob(raw_scores)
    e, _ = eer(raw_scores, labels)
    d = at_threshold(prob, labels, thr_prob)
    d.update({"eer": e, "auc": auc(raw_scores, labels), "cllr": cllr(cal.llr(raw_scores), labels)})
    return d
