"""Shared preprocessing: the ONE module used by training, evaluation, the notebook and the API.

decode -> mono 16 kHz float32 -> RMS loudness normalisation -> edge silence trim
-> fixed 4 s window (training) or 4 s / 2 s sliding windows (inference).

If anything here changes, every model must be retrained: the reported results only
describe the deployed model if both see identical audio (tests/test_preprocessing.py).
"""
from __future__ import annotations

import io
import subprocess
from dataclasses import dataclass

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from . import config

SR = 16000


class AudioDecodeError(ValueError):
    pass


def _ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _decode_ffmpeg(data: bytes, sr: int) -> np.ndarray:
    cmd = [_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    p = subprocess.run(cmd, input=data, capture_output=True, timeout=120)
    if p.returncode != 0 or not p.stdout:
        raise AudioDecodeError(f"ffmpeg could not decode audio: {p.stderr.decode(errors='ignore')[:200]}")
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def decode(data: bytes | str, sr: int = SR) -> np.ndarray:
    """Decode bytes or a path to mono float32 at `sr`. Raises AudioDecodeError."""
    if not isinstance(data, (bytes, bytearray)):
        with open(data, "rb") as f:
            data = f.read()
    try:
        x, file_sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
    except Exception:
        x = _decode_ffmpeg(data, sr)  # m4a, some mp3/opus
        file_sr = sr
    if x.size == 0 or not np.isfinite(x).all():
        raise AudioDecodeError("empty or non-finite audio")
    if file_sr != sr:
        g = np.gcd(int(file_sr), int(sr))
        x = resample_poly(x, sr // g, int(file_sr) // g).astype(np.float32)
    return x.astype(np.float32)


def rms_normalise(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if rms < 1e-8:
        return x
    y = x * (10 ** (target_dbfs / 20) / rms)
    peak = float(np.max(np.abs(y)))
    if peak > 0.999:  # never clip
        y = y * (0.999 / peak)
    return y.astype(np.float32)


def trim_bounds(x: np.ndarray, sr: int, top_db: float, frame_ms: float) -> tuple[int, int]:
    """(start, end) sample indices of the non-silent region (frame energy within top_db of the peak)."""
    n = max(1, int(sr * frame_ms / 1000))
    nf = len(x) // n
    if nf < 2:
        return 0, len(x)
    e = np.sqrt(np.mean(x[: nf * n].reshape(nf, n).astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(e)
    keep = np.where(db > db.max() - top_db)[0]
    if keep.size == 0:
        return 0, len(x)
    return keep[0] * n, (keep[-1] + 1) * n


def trim_silence(x: np.ndarray, sr: int, top_db: float, frame_ms: float) -> np.ndarray:
    s, e = trim_bounds(x, sr, top_db, frame_ms)
    return x[s:e]


def clean(x: np.ndarray) -> np.ndarray:
    """Decoded waveform -> normalised, trimmed waveform (no windowing)."""
    a = config.load().audio
    x = rms_normalise(x, a.target_rms_dbfs)
    x = trim_silence(x, SR, a.trim_top_db, a.trim_frame_ms)
    # quantise to 16-bit so cached training audio and API audio are bit-identical
    return from_int16(to_int16(x))


def fix_length(x: np.ndarray, n: int) -> np.ndarray:
    """Cut to the first n samples, or repeat-pad (no zero padding: zeros = silence shortcut)."""
    if len(x) >= n:
        return x[:n]
    reps = int(np.ceil(n / max(1, len(x))))
    return np.tile(x, reps)[:n]


def window_samples() -> int:
    return int(config.load().audio.window_s * SR)


def training_clip(x: np.ndarray) -> np.ndarray:
    return fix_length(clean(x), window_samples())


@dataclass
class Window:
    start_s: float
    end_s: float
    audio: np.ndarray


def inference_windows(x: np.ndarray) -> list[Window]:
    """Cleaned waveform -> 4 s windows with 2 s hop (last window aligned to the end)."""
    a = config.load().audio
    n = window_samples()
    hop = int(a.hop_s * SR)
    if len(x) <= n:
        return [Window(0.0, len(x) / SR, fix_length(x, n))]
    starts = list(range(0, len(x) - n + 1, hop))
    if starts[-1] + n < len(x):
        starts.append(len(x) - n)
    return [Window(s / SR, (s + n) / SR, x[s: s + n]) for s in starts]


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def from_int16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) / 32767.0)


def highband_ratio(x: np.ndarray, sr: int = SR, cutoff_hz: float = 4000.0) -> float:
    """Share of spectral energy above cutoff_hz. Phone (8 kHz) audio has almost none above 4 kHz."""
    P = np.abs(np.fft.rfft(np.asarray(x, np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float(P[f >= cutoff_hz].sum() / (P.sum() + 1e-20))
