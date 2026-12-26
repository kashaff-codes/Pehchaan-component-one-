"""Cache the modern TTS set (scripts/make_modern_tts.py) for training and add it to the manifest.

  tts_train  trained voices x train texts: up to 3 windows per file (start, middle, end), so the model
             also learns mid-utterance windows, which the API scores with its 4 s / 2 s sliding windows
  tts_val    a tenth of those files (by hash), one window each: checkpoint selection and calibration only
  tts_test   everything else (test voices, test texts, held-out engines): never trained on or tuned on;
             scored per FILE by scripts/eval_files.py, the way the API scores an upload

    python scripts/add_modern_tts.py
    python scripts/add_modern_tts.py --test-only   # refresh only tts_test rows (e.g. a held-out engine added later)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

from pehchaan.voice import audio, config, data  # noqa: E402


def _windows(args):
    path, k = args
    try:
        raw = Path(path).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        c = audio.clean(audio.decode(raw))
        if len(c) / audio.SR < config.load().audio.min_duration_s:
            return path, sha, []
        n = audio.window_samples()
        starts = [0]
        if k > 1 and len(c) > 1.5 * n:
            starts += [(len(c) - n) // 2, len(c) - n][: k - 1]
        return path, sha, [audio.to_int16(audio.fix_length(c[s:], n)) for s in starts]
    except Exception:
        return path, None, []


def build(df: pd.DataFrame, name: str, k: int) -> pd.DataFrame:
    rows, clips = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for (path, sha, ws), (_, r) in tqdm(zip(ex.map(_windows, [(p, k) for p in df.path], chunksize=16), df.iterrows()),
                                            total=len(df), desc=name):
            for j, w in enumerate(ws):
                rows.append({**r.to_dict(), "sha256": f"{sha}:{j}" if j else sha, "cache_index": len(clips)})
                clips.append(w)
    np.save(Path(config.load().paths.work) / "cache" / f"{name}.npy", np.stack(clips))
    out = pd.DataFrame(rows)
    out["cache"] = name
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    a = ap.parse_args()
    base = Path(config.load().paths.data_root) / "raw" / "modern_tts"
    idx = pd.read_csv(base / "index.csv")
    idx["path"] = [(base / r).as_posix() for r in idx.rel]
    idx = idx.assign(dataset="modern_tts", file=[Path(p).stem for p in idx.path], speaker=idx.voice, gender="unknown",
                     attack=idx.engine, attack_tag="-", codec="-", language=idx.lang,
                     licence="synthetic output of " + idx.engine + " (research use)", label=1, key="spoof", generator=idx.engine)
    tr = idx[idx.split == "train"]
    is_val = np.array([int(hashlib.sha256(p.encode()).hexdigest()[:6], 16) % 10 == 0 for p in tr.path])
    parts = [] if a.test_only else [build(tr[~is_val], "tts_train", 3).assign(split="tts_train"),
                                     build(tr[is_val], "tts_val", 1).assign(split="tts_val")]
    test = idx[idx.split == "test"].copy()
    test["sha256"], test["cache"], test["cache_index"], test["split"] = test.path, "tts_test", np.arange(len(test)), "tts_test"
    parts.append(test)
    man = data.load_manifest()
    man = man[~man.cache.isin(["tts_test"] if a.test_only else ["tts_train", "tts_val", "tts_test"])]
    new = pd.concat(parts, ignore_index=True)
    man = pd.concat([man, new[[c for c in data.MANIFEST_COLS if c in new.columns]]], ignore_index=True)
    man.to_csv(data.manifest_path(), index=False)
    print(new.groupby(["cache", "generator"]).size().to_string())


if __name__ == "__main__":
    main()
