"""Datasets -> data manifest -> cached 4 s clips.

Nothing is trained or tested unless it is in the manifest (results/manifest.csv).
Official ASVspoof 5 partitions are kept as given (speaker-disjoint); never re-split.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import audio, config

PROTO_COLS = ["speaker", "file", "gender", "codec", "codec_q", "codec_seed", "attack_tag", "attack", "key", "tmp"]
SPLIT_PROTO = {"train": "ASVspoof5.train.tsv", "dev": "ASVspoof5.dev.track_1.tsv", "eval": "ASVspoof5.eval.track_1.tsv"}
SPLIT_TARS = {"train": "flac_T_*.tar", "dev": "flac_D_*.tar", "eval": "flac_E_*.tar"}
SPLIT_DIR = {"train": "flac_T", "dev": "flac_D", "eval": "flac_E_eval"}

LIC_ASV = "ODC-By-1.0"
LIC_URDU = "CC-BY-NC-4.0 (non-commercial)"


# --------------------------------------------------------------------------- ASVspoof 5
def read_protocol(split: str) -> pd.DataFrame:
    p = Path(config.load().paths.asvspoof5) / SPLIT_PROTO[split]
    df = pd.read_csv(p, sep=" ", header=None, names=PROTO_COLS, dtype=str)
    df["label"] = (df["key"] == "spoof").astype(int)
    df["split"] = split
    return df


def extract_available(split: str) -> list[str]:
    """Extract every complete FLAC from the (possibly still-downloading) tars of a split.

    Tars are uncompressed and sequential, so a partial download holds complete files up to
    the truncation point. Idempotent: already-extracted files are skipped.
    """
    root = Path(config.load().paths.asvspoof5)
    out = Path(config.load().paths.work) / "asvspoof5"
    out.mkdir(parents=True, exist_ok=True)
    got = []
    for tp in sorted(root.glob(SPLIT_TARS[split])):
        try:
            with tarfile.open(tp, "r:") as tf:
                while True:
                    try:
                        m = tf.next()
                    except (tarfile.ReadError, EOFError, OSError):
                        break  # truncated tail of a partial download
                    if m is None:
                        break
                    if not m.isfile() or not m.name.endswith(".flac"):
                        continue
                    dst = out / Path(m.name).name
                    if not dst.exists():
                        f = tf.extractfile(m)
                        try:
                            data = f.read()
                        except (tarfile.ReadError, EOFError, OSError):
                            break
                        if len(data) != m.size:
                            break
                        tmp = dst.with_suffix(".part")
                        tmp.write_bytes(data)
                        tmp.replace(dst)
                    got.append(Path(m.name).stem)
        except tarfile.ReadError:
            continue
    return got


def available_files(split: str) -> set[str]:
    out = Path(config.load().paths.work) / "asvspoof5"
    prefix = {"train": "T_", "dev": "D_", "eval": "E_"}[split]
    return {p.stem for p in out.glob(f"{prefix}*.flac")}


def sample_asv(split: str, rng: np.random.Generator) -> pd.DataFrame:
    cfg = config.load()
    df = read_protocol(split)
    have = available_files(split)
    df = df[df["file"].isin(have)].copy()
    n = int(cfg.subset[split])
    if split == "train" and cfg.subset.balance_train:
        bona, spoof = df[df.label == 0], df[df.label == 1]
        k = min(len(bona), len(spoof), n // 2)
        # stratify spoof across attacks so all training attacks are covered
        per = max(1, k // max(1, spoof.attack.nunique()))
        sp = spoof.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).groupby("attack").head(per)
        df = pd.concat([bona.sample(k, random_state=int(rng.integers(1 << 31))), sp])
    elif len(df) > n:
        # stratified by (attack, codec) so every condition present stays present
        frac = n / len(df)
        df = df.groupby(["attack", "codec"]).sample(frac=frac, random_state=int(rng.integers(1 << 31)))
    df["dataset"] = "asvspoof5"
    df["language"] = "en"
    df["licence"] = LIC_ASV
    df["path"] = [str(Path(cfg.paths.work) / "asvspoof5" / f"{f}.flac") for f in df["file"]]
    df["generator"] = df["attack"]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- LUMS Urdu
def scan_urdu() -> pd.DataFrame:
    root = Path(config.load().paths.lums_urdu)
    rows = []
    for p in root.rglob("*"):
        if p.suffix.lower() not in {".wav", ".flac", ".mp3", ".ogg"}:
            continue
        parts = p.relative_to(root).parts
        top = parts[0].lower()
        if top.startswith("bonafide"):
            gen, label = "bonafide", 0
        elif "tacotron" in top:
            gen, label = "tacotron", 1
        elif "vits" in top or top == "spoofed_tts":  # HF folder Spoofed_TTS = the paper's "VITS TTS" part
            gen, label = "vits", 1
        else:
            continue
        spk = next((q for q in parts if q.lower().startswith("speaker")), "unknown")
        rows.append({"file": p.stem, "path": str(p), "speaker": spk, "generator": gen, "label": label})
    return pd.DataFrame(rows)


def sample_urdu(rng: np.random.Generator) -> pd.DataFrame:
    df = scan_urdu()
    if df.empty:
        return df
    n = int(config.load().subset.urdu)
    per = n // df.generator.nunique()
    # balanced across generators, spread over speakers
    df = df.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).groupby("generator").head(per)
    df["dataset"] = "lums_urdu"
    df["language"] = "ur"
    df["licence"] = LIC_URDU
    df["split"] = "urdu_test"
    df["attack"] = df["generator"].where(df.label == 1, "bonafide")
    df["codec"] = "-"
    df["attack_tag"] = "-"
    df["gender"] = "unknown"
    df["key"] = np.where(df.label == 1, "spoof", "bonafide")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- preprocessing
def _prep_one(path: str):
    """Worker: raw file -> (sha256, cached int16 clip, shortcut metadata)."""
    try:
        raw = Path(path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        x = audio.decode(raw)
        raw_dur = len(x) / audio.SR
        raw_rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
        c = audio.clean(x)
        a = config.load().audio
        if len(c) / audio.SR < a.min_duration_s:
            return path, None, {"error": "too_short"}
        # leading/trailing silence that trimming removed (shortcut check)
        xn = audio.rms_normalise(x, a.target_rms_dbfs)
        s, e = audio.trim_bounds(xn, audio.SR, a.trim_top_db, a.trim_frame_ms)
        lead, trail = s / audio.SR, (len(xn) - e) / audio.SR
        clip = audio.to_int16(audio.fix_length(c, audio.window_samples()))
        meta = {"sha256": sha, "raw_duration_s": raw_dur, "trimmed_duration_s": len(c) / audio.SR,
                "raw_rms_db": 20 * np.log10(raw_rms), "lead_sil_s": lead, "trail_sil_s": trail}
        return path, clip, meta
    except Exception as e:  # unreadable -> rejected, logged in manifest
        return path, None, {"error": f"{type(e).__name__}: {str(e)[:80]}"}


def preprocess(df: pd.DataFrame, name: str, workers: int = 4) -> pd.DataFrame:
    """Cache clips for a split into work/cache/<name>.npy; returns manifest rows (dedup by sha256)."""
    cache = Path(config.load().paths.work) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    paths = df["path"].tolist()
    clips, metas = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for p, clip, meta in tqdm(ex.map(_prep_one, paths, chunksize=32), total=len(paths), desc=f"prep {name}"):
            metas[p] = meta
            if clip is not None:
                clips[p] = clip
    m = pd.DataFrame([{"path": p, **metas[p]} for p in paths])
    out = df.merge(m, on="path", how="left")
    out["rejected"] = out["error"].notna() if "error" in out else False
    ok = out[~out["rejected"]].drop_duplicates("sha256")
    ok = ok.reset_index(drop=True)
    arr = np.stack([clips[p] for p in ok["path"]]) if len(ok) else np.zeros((0, audio.window_samples()), np.int16)
    np.save(cache / f"{name}.npy", arr)
    ok["cache_index"] = np.arange(len(ok))
    ok["cache"] = name
    rej = out[out["rejected"]]
    if len(rej):
        rej.to_csv(Path(config.path("results")) / f"rejected_{name}.csv", index=False)
    return ok


def _aug_one(args):
    from .augment import augment
    clip, seed = args
    rng = np.random.default_rng(seed)  # per-clip seed: reproducible regardless of worker order
    y, d = augment(audio.from_int16(clip), rng)
    return audio.to_int16(audio.fix_length(y, len(clip))), d


def augment_cache(name: str = "train", seed: int = 42, workers: int = 4, chunk: int = 2000) -> pd.DataFrame:
    """Offline augmentation of the cached training clips -> <name>_aug.npy (same row order).

    Streams: the input is memory-mapped and the output written chunk by chunk to a memory-mapped
    .npy, so RAM stays at a few hundred MB whatever the size of the training set."""
    from .augment import available_codecs
    cache = Path(config.load().paths.work) / "cache"
    X = np.load(cache / f"{name}.npy", mmap_mode="r")
    tmp = cache / f"{name}_aug.tmp.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16, shape=X.shape)
    desc = []
    c = config.load().augment
    rng_e = np.random.default_rng(seed + 7)
    sel_all = np.where(rng_e.random(len(X)) < c.get("p_encodec", 0))[0] if c.get("p_encodec", 0) > 0 else np.array([], int)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for s0 in tqdm(range(0, len(X), chunk), desc=f"augment {name}"):
            jobs = [(np.array(X[i]), seed * 1_000_003 + i) for i in range(s0, min(len(X), s0 + chunk))]
            res = list(ex.map(_aug_one, jobs, chunksize=16))
            out[s0:s0 + len(res)] = np.stack([r[0] for r in res])
            desc += [r[1] for r in res]
    # neural codec (EnCodec) on a share of the augmented copies; after an MP3 round trip this is C07-like
    if len(sel_all):
        from .augment import encodec_roundtrip_batch
        for s0 in range(0, len(sel_all), chunk):
            sel = sel_all[s0:s0 + chunk]
            y, d = encodec_roundtrip_batch(audio.from_int16(out[sel]), rng_e, c.encodec_bandwidths)
            out[sel] = audio.to_int16(y)
            for k, i in enumerate(sel):
                desc[i] = (desc[i] + "+" if desc[i] != "none" else "") + d[k]
    out.flush(); del out
    tmp.replace(cache / f"{name}_aug.npy")
    info = {"codecs_available": available_codecs(), "n": len(X), "encodec": int(len(sel_all))}
    (Path(config.path("results")) / ("augmentation.json" if name == "train" else f"augmentation_{name}.json")).write_text(json.dumps(info, indent=2))
    return pd.DataFrame({"aug": desc})


def load_cache(name: str) -> np.ndarray:
    return np.load(Path(config.load().paths.work) / "cache" / f"{name}.npy", mmap_mode="r")


MANIFEST_COLS = ["sha256", "dataset", "file", "speaker", "gender", "attack", "attack_tag", "codec", "language",
                 "licence", "split", "label", "key", "generator", "cache", "cache_index", "raw_duration_s",
                 "trimmed_duration_s", "raw_rms_db", "lead_sil_s", "trail_sil_s", "path"]


def manifest_path() -> Path:
    return Path(config.path("results")) / "manifest.csv"


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(manifest_path(), dtype={"codec": str, "attack_tag": str})
