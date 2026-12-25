"""Training-only augmentation (both classes): codec round trips, phone band, noise, reverb, gain, speed.

Test sets are never augmented; codec/channel tests use ASVspoof 5's fixed conditions.
"""
from __future__ import annotations

import subprocess
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve, lfilter, resample_poly

from . import config
from .audio import SR, _ffmpeg_exe

CODEC_ARGS = {
    # name: (encoder args, container, sample rate for the encode, bitrates kbps)
    "opus": (["-c:a", "libopus"], "ogg", 16000, [6, 12, 16, 24, 32]),
    "amr": (["-c:a", "libopencore_amrnb"], "amr", 8000, [4.75, 7.95, 12.2]),
    "mp3": (["-c:a", "libmp3lame"], "mp3", 16000, [16, 32, 64]),
    "aac": (["-c:a", "aac"], "adts", 16000, [16, 32, 64]),
}


@lru_cache(maxsize=1)
def available_codecs() -> list[str]:
    try:
        out = subprocess.run([_ffmpeg_exe(), "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return []
    want = {"opus": "libopus", "amr": "libopencore_amrnb", "mp3": "libmp3lame", "aac": " aac "}
    return [k for k, enc in want.items() if enc in out and k in config.load().augment.codecs]


def codec_roundtrip(x: np.ndarray, codec: str, rng: np.random.Generator) -> np.ndarray:
    args, fmt, enc_sr, rates = CODEC_ARGS[codec]
    br = rates[rng.integers(len(rates))]
    pcm = np.clip(x, -1, 1).astype(np.float32).tobytes()
    exe = _ffmpeg_exe()
    enc = subprocess.run([exe, "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                          "-ar", str(enc_sr), *args, "-b:a", f"{br}k", "-f", fmt, "pipe:1"],
                         input=pcm, capture_output=True, timeout=60)
    if enc.returncode != 0 or not enc.stdout:
        return x
    dec = subprocess.run([exe, "-nostdin", "-v", "error", "-f", fmt, "-i", "pipe:0", "-f", "f32le", "-ac", "1",
                          "-ar", str(SR), "pipe:1"], input=enc.stdout, capture_output=True, timeout=60)
    if dec.returncode != 0 or not dec.stdout:
        return x
    y = np.frombuffer(dec.stdout, dtype=np.float32).copy()
    return y


def narrowband(x: np.ndarray) -> np.ndarray:
    return resample_poly(resample_poly(x, 1, 2), 2, 1).astype(np.float32)[: len(x)]


def add_noise(x: np.ndarray, rng, snr_db: float) -> np.ndarray:
    # coloured noise: white noise through a random one-pole low-pass
    a = rng.uniform(0.0, 0.95)
    n = lfilter([1.0], [1.0, -a], rng.standard_normal(len(x))).astype(np.float32)
    px = np.mean(x ** 2) + 1e-12
    pn = np.mean(n ** 2) + 1e-12
    return (x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def add_reverb(x: np.ndarray, rng) -> np.ndarray:
    rt60 = rng.uniform(0.2, 0.7)
    L = int(SR * rt60)
    t = np.arange(L) / SR
    ir = rng.standard_normal(L) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    ir /= np.sqrt(np.sum(ir ** 2))
    y = fftconvolve(x, ir)[: len(x)]
    return y.astype(np.float32)


def speed(x: np.ndarray, factor: float) -> np.ndarray:
    up, down = int(round(1000 / factor)), 1000
    return resample_poly(x, up, down).astype(np.float32)


def augment(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Random chain on a cleaned waveform. Returns (audio, description)."""
    c = config.load().augment
    ops = []
    if rng.random() < c.p_speed:
        f = rng.uniform(*c.speed); x = speed(x, f); ops.append(f"speed{f:.2f}")
    if rng.random() < c.p_reverb:
        x = add_reverb(x, rng); ops.append("reverb")
    if rng.random() < c.p_noise:
        s = rng.uniform(*c.snr_db); x = add_noise(x, rng, s); ops.append(f"noise{s:.0f}dB")
    if rng.random() < c.p_narrowband:
        x = narrowband(x); ops.append("nb8k")
    codecs = available_codecs()
    if codecs and rng.random() < c.p_codec:
        k = codecs[rng.integers(len(codecs))]; x = codec_roundtrip(x, k, rng); ops.append(k)
    if rng.random() < c.p_gain:
        g = rng.uniform(*c.gain_db); x = x * 10 ** (g / 20); ops.append(f"gain{g:+.0f}dB")
    x = np.clip(x, -1, 1).astype(np.float32)
    return x, "+".join(ops) or "none"


def encodec_roundtrip_batch(X: np.ndarray, rng: np.random.Generator, bandwidths, batch: int = 16) -> tuple[np.ndarray, list[str]]:
    """Neural-codec round trip (EnCodec 24 kHz, as in ASVspoof 5 conditions C04 and C07) on a batch of
    16 kHz float clips; each clip gets a random bandwidth. Runs on the GPU when there is one."""
    import torch
    from transformers import EncodecModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = EncodecModel.from_pretrained("facebook/encodec_24khz").to(device).eval()
    n = X.shape[1]
    out = np.empty_like(X, dtype=np.float32)
    bws = rng.choice(np.asarray(bandwidths, dtype=float), size=len(X))
    for bw in sorted(set(bws.tolist())):
        idx = np.where(bws == bw)[0]
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            x24 = resample_poly(X[j], 3, 2, axis=1).astype(np.float32)
            t = torch.from_numpy(x24).unsqueeze(1).to(device)
            with torch.no_grad():
                enc = m.encode(t, bandwidth=float(bw))
                y = m.decode(enc.audio_codes, enc.audio_scales)[0]
            y16 = resample_poly(y.squeeze(1).float().cpu().numpy(), 2, 3, axis=1)
            if y16.shape[1] < n:
                y16 = np.pad(y16, ((0, 0), (0, n - y16.shape[1])))
            out[j] = np.clip(y16[:, :n], -1, 1)
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, [f"encodec{b:g}k" for b in bws]
