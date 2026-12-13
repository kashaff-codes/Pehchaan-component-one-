"""The API and training must see identical audio (plan: shared preprocessing)."""
import io

import numpy as np
import soundfile as sf

from pehchaan.voice import audio


def _wav_bytes(x, sr=16000):
    b = io.BytesIO()
    sf.write(b, x, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def _tone(sec=6.0, sr=16000, lead=0.5, trail=0.7):
    t = np.arange(int(sec * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return np.concatenate([np.zeros(int(lead * sr)), x, np.zeros(int(trail * sr))]).astype(np.float32)


def test_training_and_api_paths_identical():
    raw = _wav_bytes(_tone())
    x = audio.decode(raw)
    train_clip = audio.from_int16(audio.to_int16(audio.training_clip(x)))  # what the cache stores
    api_first = audio.inference_windows(audio.clean(audio.decode(raw)))[0].audio
    np.testing.assert_array_equal(train_clip, api_first)


def test_resample_and_mono():
    x = np.stack([_tone(sr=44100), _tone(sr=44100)], axis=1)
    y = audio.decode(_wav_bytes(x, 44100))
    assert y.ndim == 1 and abs(len(y) / 16000 - len(x) / 44100) < 0.01


def test_silence_trimmed_and_loudness_normalised():
    x = audio.decode(_wav_bytes(_tone(lead=1.0, trail=1.0)))
    c = audio.clean(x)
    assert len(c) < len(x) - 1.5 * 16000
    db = lambda v: 20 * np.log10(np.sqrt(np.mean(v ** 2)))
    # loudness is normalised on the whole clip, then silence is trimmed (same order in training and the API),
    # so the trimmed clip is at -23 dBFS or slightly louder, never quieter
    assert abs(db(audio.rms_normalise(x, -23.0)) - (-23.0)) < 0.5
    assert -23.5 < db(c) < -18.0


def test_windows_cover_recording():
    c = np.random.default_rng(0).standard_normal(16000 * 11).astype(np.float32) * 0.1
    w = audio.inference_windows(c)
    assert all(len(v.audio) == audio.window_samples() for v in w)
    assert w[0].start_s == 0 and abs(w[-1].end_s - 11.0) < 1e-6
    assert all(b.start_s - a.start_s <= 2.0 + 1e-9 for a, b in zip(w, w[1:]))


def test_short_clip_repeat_padded_not_zero_padded():
    x = np.ones(16000, np.float32) * 0.1
    y = audio.fix_length(x, 64000)
    assert len(y) == 64000 and np.all(y != 0)


def test_rejects_garbage():
    import pytest
    with pytest.raises(audio.AudioDecodeError):
        audio.decode(b"not audio at all" * 100)
