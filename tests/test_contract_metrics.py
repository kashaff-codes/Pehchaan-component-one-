import numpy as np
import pytest

from pehchaan.common import contract
from pehchaan.voice import metrics


def test_bands_and_wording():
    b = contract.Bands(0.3, 0.7)
    assert b.label(0.9) == contract.LABEL_SIGNS
    assert b.label(0.7) == contract.LABEL_SIGNS
    assert b.label(0.5) == contract.LABEL_INCONCLUSIVE
    assert b.label(0.1) == contract.LABEL_NO_SIGNS
    r = contract.make_result(modality="audio", score=0.91, bands=b, sha256="ab" * 32, model_version="pehchaan-voice-0.1",
                             duration_s=42.0, segments=[contract.Segment(12.0, 16.0, 0.91)]).to_dict()
    assert r["statement"] == "Signs consistent with AI generation were detected. This is a screening result, not proof."
    assert set(r) == {"modality", "score", "label", "statement", "duration_s", "segments", "sha256", "model_version", "timestamp"}
    assert r["timestamp"].endswith("+05:00")


def test_invalid_bands():
    with pytest.raises(ValueError):
        contract.Bands(0.8, 0.2)


def test_eer_perfect_and_random():
    y = np.array([0] * 500 + [1] * 500)
    assert metrics.eer(np.r_[np.zeros(500), np.ones(500)], y)[0] == 0.0
    e, _ = metrics.eer(np.random.default_rng(0).random(1000), y)
    assert 0.4 < e < 0.6


def test_cllr_bounds():
    y = np.array([0] * 100 + [1] * 100)
    assert metrics.cllr(np.zeros(200), y) == pytest.approx(1.0)
    assert metrics.cllr(np.r_[-20 * np.ones(100), 20 * np.ones(100)], y) < 1e-6


def test_calibrator_monotone():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(-1, 1, 300), rng.normal(1, 1, 300)]
    y = np.r_[np.zeros(300), np.ones(300)]
    c = metrics.Calibrator.fit(s, y)
    assert c.a > 0 and 0.4 < c.prob(0.0) < 0.6


def test_wilson():
    lo, hi = metrics.wilson(10, 100)
    assert lo < 0.1 < hi
